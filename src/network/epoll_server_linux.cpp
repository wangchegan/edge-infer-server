#if defined(__linux__)

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "edge_infer/server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "edge_infer/logger.hpp"
#include "edge_infer/protocol.hpp"
#include "edge_infer/shm_pool.hpp"

namespace edge_infer {
namespace {

constexpr int kMaxEpollEvents = 128;
constexpr int kEpollWaitTimeoutMs = 500;
constexpr size_t kReadChunkBytes = 16384;
constexpr size_t kMaxShedPerWake = 1024;

// Reserved 64-bit epoll tags (ev.data.u64). Client connections use monotonic
// conn_id values starting at kFirstClientConnId so stale events for a closed
// fd can never alias a newly accepted connection reusing the same fd number.
constexpr uint64_t kTagStopEfd = 1;
constexpr uint64_t kTagResponseEfd = 2;
constexpr uint64_t kTagTcpListen = 3;
constexpr uint64_t kTagUdsListen = 4;
constexpr uint64_t kFirstClientConnId = 100;

void CloseFd(int& fd) noexcept {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
}

bool SetNonBlockingCloexec(int fd) noexcept {
  int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl < 0 || ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) < 0) {
    return false;
  }
  int fd_fl = ::fcntl(fd, F_GETFD, 0);
  if (fd_fl < 0 || ::fcntl(fd, F_SETFD, fd_fl | FD_CLOEXEC) < 0) {
    return false;
  }
  return true;
}

void DisableNagle(int fd) noexcept {
  int flag = 1;
  (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
}

// Async-signal-safe eventfd trigger (uses only raw POSIX write()).
// Preserves errno so calling RequestStop() from a POSIX signal handler never
// clobbers errno in the interrupted thread.
void SignalEventFd(int efd) noexcept {
  if (efd < 0) {
    return;
  }
  const int saved_errno = errno;
  const uint64_t one = 1;
  ssize_t n = 0;
  do {
    n = ::write(efd, &one, sizeof(one));
  } while (n < 0 && errno == EINTR);
  // If EAGAIN (counter saturated), event is already pending.
  (void)n;
  errno = saved_errno;
}

void DrainEventFd(int efd) noexcept {
  if (efd < 0) {
    return;
  }
  for (;;) {
    uint64_t val = 0;
    ssize_t n = ::read(efd, &val, sizeof(val));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;  // EAGAIN / EWOULDBLOCK or fatal
    }
    if (n == 0) {
      break;
    }
  }
}

struct PendingResponse {
  uint64_t conn_id = 0;
  std::vector<uint8_t> encoded_frame;
};

// Shared response handoff owned via shared_ptr so async scheduler callbacks
// remain safe even if the server object is torn down before scheduler drain.
struct ResponseSink {
  std::mutex mu;
  std::deque<PendingResponse> queue;
  std::atomic<int> response_efd{-1};
  std::atomic<bool> alive{true};
};

void PushResponseToSink(ResponseSink& sink, uint64_t conn_id,
                        std::vector<uint8_t> encoded_frame) {
  std::lock_guard<std::mutex> lock(sink.mu);
  if (!sink.alive.load(std::memory_order_acquire)) {
    return;
  }
  sink.queue.push_back(PendingResponse{conn_id, std::move(encoded_frame)});
  SignalEventFd(sink.response_efd.load(std::memory_order_acquire));
}

class EpollIpcServer final : public IpcNetServer {
 public:
  EpollIpcServer(const ServerConfig& cfg, InferScheduler& scheduler)
      : cfg_(cfg),
        scheduler_(scheduler),
        sink_(std::make_shared<ResponseSink>()) {}

  ~EpollIpcServer() override { Cleanup(); }

  EpollIpcServer(const EpollIpcServer&) = delete;
  EpollIpcServer& operator=(const EpollIpcServer&) = delete;

  StatusCode Init() override {
    if (initialized_) {
      return StatusCode::kOk;
    }
    if (!cfg_.enable_tcp && !cfg_.enable_uds) {
      EI_LOG_ERROR("EpollIpcServer: neither TCP nor UDS listener is enabled");
      return StatusCode::kInvalidArg;
    }

    epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    if (epoll_fd_ < 0) {
      EI_LOG_ERROR("epoll_create1 failed: " << std::strerror(errno));
      Cleanup();
      return StatusCode::kBackendError;
    }

    // Reserve an idle fd so accept4(EMFILE) can shed connections without
    // permanently stalling EPOLLET on the listening socket (libev/muduo pattern).
    idle_fd_ = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (idle_fd_ < 0) {
      EI_LOG_WARN("open(/dev/null) reserve fd failed: "
                  << std::strerror(errno));
    }

    const int sfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (sfd < 0) {
      EI_LOG_ERROR("eventfd(stop) failed: " << std::strerror(errno));
      Cleanup();
      return StatusCode::kBackendError;
    }
    stop_efd_.store(sfd, std::memory_order_release);
    if (!AddEpoll(sfd, kTagStopEfd, EPOLLIN | EPOLLET)) {
      EI_LOG_ERROR("epoll_ctl(ADD, stop_efd) failed: " << std::strerror(errno));
      Cleanup();
      return StatusCode::kBackendError;
    }

    const int rfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (rfd < 0) {
      EI_LOG_ERROR("eventfd(response) failed: " << std::strerror(errno));
      Cleanup();
      return StatusCode::kBackendError;
    }
    response_efd_ = rfd;
    sink_->response_efd.store(rfd, std::memory_order_release);
    sink_->alive.store(true, std::memory_order_release);
    if (!AddEpoll(rfd, kTagResponseEfd, EPOLLIN | EPOLLET)) {
      EI_LOG_ERROR("epoll_ctl(ADD, response_efd) failed: "
                   << std::strerror(errno));
      Cleanup();
      return StatusCode::kBackendError;
    }

    if (cfg_.enable_tcp) {
      StatusCode rc = InitTcpListener();
      if (rc != StatusCode::kOk) {
        Cleanup();
        return rc;
      }
    }

    if (cfg_.enable_uds) {
      StatusCode rc = InitUdsListener();
      if (rc != StatusCode::kOk) {
        Cleanup();
        return rc;
      }
    }

    if (!cfg_.shm_name.empty()) {
      if (!cfg_.enable_uds) {
        EI_LOG_WARN("EpollIpcServer: shm_name='" << cfg_.shm_name
                    << "' ignored because UDS listener is disabled");
      } else {
        auto arena = std::make_shared<ShmArena>();
        if (!arena->Create(cfg_.shm_name, cfg_.shm_slots,
                           cfg_.shm_slot_bytes)) {
          EI_LOG_ERROR("EpollIpcServer: failed to create POSIX SHM arena '"
                       << cfg_.shm_name << "' (slots=" << cfg_.shm_slots
                       << ", slot_bytes=" << cfg_.shm_slot_bytes << ")");
          Cleanup();
          return StatusCode::kBackendError;
        }
        shm_arena_ = std::move(arena);
        EI_LOG_INFO("EpollIpcServer POSIX SHM arena ready: name="
                    << shm_arena_->name()
                    << ", slots=" << shm_arena_->num_slots()
                    << ", slot_bytes=" << shm_arena_->slot_bytes()
                    << ", generation=" << shm_arena_->generation()
                    << ", cuda_registered="
                    << (shm_arena_->cuda_registered() ? "true" : "false"));
      }
    }

    initialized_ = true;
    return StatusCode::kOk;
  }

  void Run() override {
    if (!initialized_ || epoll_fd_ < 0) {
      EI_LOG_ERROR("EpollIpcServer::Run called before successful Init()");
      return;
    }

    std::vector<epoll_event> events(kMaxEpollEvents);
    auto last_sweep = std::chrono::steady_clock::now();

    while (!stop_requested_.load(std::memory_order_acquire)) {
      const int n = ::epoll_wait(epoll_fd_, events.data(), kMaxEpollEvents,
                                 kEpollWaitTimeoutMs);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        EI_LOG_ERROR("epoll_wait failed: " << std::strerror(errno));
        break;
      }

      for (int i = 0; i < n; ++i) {
        const uint64_t tag = events[static_cast<size_t>(i)].data.u64;
        const uint32_t ev = events[static_cast<size_t>(i)].events;

        if (tag == kTagStopEfd) {
          DrainEventFd(stop_efd_.load(std::memory_order_acquire));
          stop_requested_.store(true, std::memory_order_release);
          break;
        }
        if (tag == kTagResponseEfd) {
          DrainEventFd(response_efd_);
          DrainPendingResponses();
          continue;
        }
        if (tag == kTagTcpListen) {
          AcceptLoop(tcp_listen_fd_, /*is_tcp=*/true);
          continue;
        }
        if (tag == kTagUdsListen) {
          AcceptLoop(uds_listen_fd_, /*is_tcp=*/false);
          continue;
        }

        // Client socket event: resolve via unique monotonic conn_id -> fd ->
        // Connection so stale events from an earlier closed fd in the same
        // epoll_wait batch are safely ignored even if the fd was reused.
        Connection* conn = FindConnectionById(tag);
        if (conn == nullptr) {
          continue;
        }

        if ((ev & EPOLLERR) != 0) {
          CloseConnection(conn->fd);
          continue;
        }

        if (conn->close_after_write && (ev & EPOLLHUP) != 0) {
          CloseConnection(conn->fd);
          continue;
        }

        const uint32_t read_mask =
            EPOLLIN | EPOLLHUP
#ifdef EPOLLRDHUP
            | EPOLLRDHUP
#endif
            ;
        if (!conn->close_after_write && (ev & read_mask) != 0) {
          HandleClientRead(tag);
          conn = FindConnectionById(tag);
          if (conn == nullptr) {
            continue;
          }
        }

        if ((ev & EPOLLOUT) != 0) {
          HandleClientWrite(tag);
        }
      }

      // Sweep idle connections and re-arm any FD-exhausted listeners
      // periodically even under continuous load.
      const auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                last_sweep)
              .count() >= kEpollWaitTimeoutMs) {
        if (cfg_.idle_timeout_sec > 0) {
          SweepIdleConnections(now);
        }
        RearmStalledListeners();
        last_sweep = now;
      }
    }

    // Drain any last ready responses before closing client connections.
    CloseAllConnections();
    EI_LOG_INFO("EpollIpcServer event loop exited cleanly");
  }

  // 100% async-signal-safe: lock-free atomic ops + raw POSIX write(eventfd).
  void RequestStop() override {
    stop_requested_.store(true, std::memory_order_release);
    const int sfd = stop_efd_.load(std::memory_order_acquire);
    SignalEventFd(sfd);
  }

  uint16_t bound_tcp_port() const override {
    return bound_tcp_port_.load(std::memory_order_acquire);
  }

  size_t active_connections() const override {
    return active_connections_.load(std::memory_order_acquire);
  }

 private:
  struct Connection {
    int fd = -1;
    uint64_t conn_id = 0;
    bool is_tcp = true;
    bool epollout_armed = false;
    bool close_after_write = false;
    size_t inflight_requests = 0;
    FrameDecoder decoder;
    std::deque<std::vector<uint8_t>> write_queue;
    size_t write_offset = 0;
    std::chrono::steady_clock::time_point last_active{};
  };

  bool AddEpoll(int fd, uint64_t tag, uint32_t events) noexcept {
    epoll_event ev{};
    ev.events = events;
    ev.data.u64 = tag;
    return ::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev) == 0;
  }

  bool ModEpoll(int fd, uint64_t tag, uint32_t events) noexcept {
    epoll_event ev{};
    ev.events = events;
    ev.data.u64 = tag;
    return ::epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, fd, &ev) == 0;
  }

  void DelEpoll(int fd) noexcept {
    if (epoll_fd_ >= 0 && fd >= 0) {
      (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
    }
  }

  Connection* FindConnectionById(uint64_t conn_id) noexcept {
    auto id_it = id_to_fd_.find(conn_id);
    if (id_it == id_to_fd_.end()) {
      return nullptr;
    }
    auto conn_it = connections_.find(id_it->second);
    if (conn_it == connections_.end()) {
      return nullptr;
    }
    if (conn_it->second->conn_id != conn_id) {
      return nullptr;
    }
    return conn_it->second.get();
  }

  void RearmStalledListeners() noexcept {
    if (idle_fd_ < 0) {
      idle_fd_ = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    }
    if (tcp_accept_stalled_ && tcp_listen_fd_ >= 0) {
      if (ModEpoll(tcp_listen_fd_, kTagTcpListen, EPOLLIN | EPOLLET)) {
        tcp_accept_stalled_ = false;
      }
    }
    if (uds_accept_stalled_ && uds_listen_fd_ >= 0) {
      if (ModEpoll(uds_listen_fd_, kTagUdsListen, EPOLLIN | EPOLLET)) {
        uds_accept_stalled_ = false;
      }
    }
  }

  StatusCode InitTcpListener() {
    tcp_listen_fd_ =
        ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (tcp_listen_fd_ < 0) {
      EI_LOG_ERROR("socket(AF_INET) failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    int opt = 1;
    if (::setsockopt(tcp_listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt,
                     sizeof(opt)) < 0) {
      EI_LOG_WARN("setsockopt(SO_REUSEADDR) failed: " << std::strerror(errno));
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg_.tcp_port);
    if (cfg_.tcp_host.empty() || cfg_.tcp_host == "0.0.0.0") {
      addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (cfg_.tcp_host == "localhost") {
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    } else {
      const int pton_rc =
          ::inet_pton(AF_INET, cfg_.tcp_host.c_str(), &addr.sin_addr);
      if (pton_rc != 1) {
        EI_LOG_ERROR("Invalid TCP bind address: " << cfg_.tcp_host);
        return StatusCode::kInvalidArg;
      }
    }

    if (::bind(tcp_listen_fd_, reinterpret_cast<sockaddr*>(&addr),
               sizeof(addr)) < 0) {
      EI_LOG_ERROR("bind(TCP " << cfg_.tcp_host << ":" << cfg_.tcp_port
                               << ") failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    if (::listen(tcp_listen_fd_, SOMAXCONN) < 0) {
      EI_LOG_ERROR("listen(TCP) failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    sockaddr_in bound{};
    socklen_t bound_len = sizeof(bound);
    if (::getsockname(tcp_listen_fd_, reinterpret_cast<sockaddr*>(&bound),
                      &bound_len) == 0) {
      bound_tcp_port_.store(ntohs(bound.sin_port), std::memory_order_release);
    } else {
      bound_tcp_port_.store(cfg_.tcp_port, std::memory_order_release);
    }

    if (!AddEpoll(tcp_listen_fd_, kTagTcpListen, EPOLLIN | EPOLLET)) {
      EI_LOG_ERROR("epoll_ctl(ADD, tcp_listen_fd) failed: "
                   << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    EI_LOG_INFO("EpollIpcServer TCP listening on "
                << cfg_.tcp_host << ":" << bound_tcp_port());
    return StatusCode::kOk;
  }

  StatusCode InitUdsListener() {
    if (cfg_.uds_path.empty()) {
      EI_LOG_ERROR("UDS path cannot be empty when enable_uds=true");
      return StatusCode::kInvalidArg;
    }

    sockaddr_un addr{};
    if (cfg_.uds_path.size() >= sizeof(addr.sun_path)) {
      EI_LOG_ERROR("UDS path too long (" << cfg_.uds_path.size()
                                         << " >= " << sizeof(addr.sun_path)
                                         << "): " << cfg_.uds_path);
      return StatusCode::kInvalidArg;
    }

    // Remove stale socket file if present.
    if (::unlink(cfg_.uds_path.c_str()) < 0 && errno != ENOENT) {
      EI_LOG_WARN("unlink(" << cfg_.uds_path
                            << ") failed: " << std::strerror(errno));
    }

    uds_listen_fd_ =
        ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (uds_listen_fd_ < 0) {
      EI_LOG_ERROR("socket(AF_UNIX) failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, cfg_.uds_path.c_str(), cfg_.uds_path.size() + 1);

    if (::bind(uds_listen_fd_, reinterpret_cast<sockaddr*>(&addr),
               sizeof(addr)) < 0) {
      EI_LOG_ERROR("bind(AF_UNIX " << cfg_.uds_path
                                   << ") failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }
    uds_bound_ = true;

    if (::listen(uds_listen_fd_, SOMAXCONN) < 0) {
      EI_LOG_ERROR("listen(AF_UNIX) failed: " << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    if (!AddEpoll(uds_listen_fd_, kTagUdsListen, EPOLLIN | EPOLLET)) {
      EI_LOG_ERROR("epoll_ctl(ADD, uds_listen_fd) failed: "
                   << std::strerror(errno));
      return StatusCode::kBackendError;
    }

    EI_LOG_INFO("EpollIpcServer UDS listening on " << cfg_.uds_path);
    return StatusCode::kOk;
  }

  void AcceptLoop(int listen_fd, bool is_tcp) {
    if (is_tcp) {
      tcp_accept_stalled_ = false;
    } else {
      uds_accept_stalled_ = false;
    }

    for (;;) {
      sockaddr_storage peer{};
      socklen_t peer_len = sizeof(peer);
      int client_fd = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&peer),
                                &peer_len, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (client_fd < 0) {
        const int err = errno;
        if (err == EINTR) {
          continue;
        }
        if (err == EAGAIN || err == EWOULDBLOCK) {
          break;  // ET drained all pending incoming connections
        }
        if (err == ECONNABORTED || err == EPROTO) {
          continue;
        }
        if (err == EMFILE || err == ENFILE) {
          // Rate-limit FD exhaustion warning to at most once per second.
          const auto now = std::chrono::steady_clock::now();
          if (!has_logged_fd_exhausted_ ||
              std::chrono::duration_cast<std::chrono::seconds>(
                  now - last_fd_exhausted_log_)
                      .count() >= 1) {
            EI_LOG_WARN("accept4 hit FD limit ("
                        << std::strerror(err)
                        << "); shedding incoming connections via idle_fd");
            last_fd_exhausted_log_ = now;
            has_logged_fd_exhausted_ = true;
          }

          // Classic libev/muduo reserve-fd pattern: temporarily free idle_fd_,
          // accept & close queued connections so EPOLLET does not stall, then
          // reopen /dev/null.
          bool drained_to_eagain = false;
          size_t shed_count = 0;
          if (idle_fd_ >= 0) {
            CloseFd(idle_fd_);
            while (shed_count < kMaxShedPerWake) {
              int drop_fd = ::accept4(listen_fd, nullptr, nullptr,
                                      SOCK_NONBLOCK | SOCK_CLOEXEC);
              if (drop_fd < 0) {
                const int drop_err = errno;
                if (drop_err == EINTR) {
                  continue;
                }
                if (drop_err == EAGAIN || drop_err == EWOULDBLOCK) {
                  drained_to_eagain = true;
                  break;
                }
                if (drop_err == ECONNABORTED || drop_err == EPROTO) {
                  continue;
                }
                break;  // Still ENFILE/EMFILE or fatal
              }
              ::close(drop_fd);
              ++shed_count;
            }
            idle_fd_ = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
          }

          if (!drained_to_eagain) {
            if (shed_count >= kMaxShedPerWake) {
              const uint64_t listen_tag =
                  is_tcp ? kTagTcpListen : kTagUdsListen;
              (void)ModEpoll(listen_fd, listen_tag, EPOLLIN | EPOLLET);
            } else {
              // Avoid tight busy-loop on persistent ENFILE / missing reserve fd
              // while still recovering on next CloseConnection or timer tick.
              if (is_tcp) {
                tcp_accept_stalled_ = true;
              } else {
                uds_accept_stalled_ = true;
              }
            }
          }
          break;
        }
        EI_LOG_WARN("accept4 failed: " << std::strerror(err));
        break;
      }

      if (cfg_.max_connections > 0 &&
          connections_.size() >= cfg_.max_connections) {
        EI_LOG_WARN("Connection limit (" << cfg_.max_connections
                                         << ") reached; rejecting fd="
                                         << client_fd);
        ::close(client_fd);
        continue;
      }

      if (!SetNonBlockingCloexec(client_fd)) {
        ::close(client_fd);
        continue;
      }

      if (is_tcp) {
        DisableNagle(client_fd);
      }

      const uint64_t conn_id = next_conn_id_++;
      uint32_t ev = EPOLLIN | EPOLLET;
#ifdef EPOLLRDHUP
      ev |= EPOLLRDHUP;
#endif
      if (!AddEpoll(client_fd, conn_id, ev)) {
        EI_LOG_ERROR("epoll_ctl(ADD, client_fd=" << client_fd << ") failed: "
                                                 << std::strerror(errno));
        ::close(client_fd);
        continue;
      }

      auto conn = std::make_unique<Connection>();
      conn->fd = client_fd;
      conn->conn_id = conn_id;
      conn->is_tcp = is_tcp;
      conn->last_active = std::chrono::steady_clock::now();

      id_to_fd_[conn_id] = client_fd;
      connections_[client_fd] = std::move(conn);
      active_connections_.store(connections_.size(), std::memory_order_release);
    }
  }

  void HandleClientRead(uint64_t conn_id) {
    Connection* conn_ptr = FindConnectionById(conn_id);
    if (conn_ptr == nullptr) {
      return;
    }
    Connection& conn = *conn_ptr;
    const int fd = conn.fd;

    uint8_t read_buf[kReadChunkBytes];
    std::vector<Frame> decoded_frames;
    bool peer_eof = false;

    for (;;) {
      ssize_t n = ::read(fd, read_buf, sizeof(read_buf));
      if (n > 0) {
        conn.last_active = std::chrono::steady_clock::now();
        conn.decoder.Feed(read_buf, static_cast<size_t>(n), decoded_frames);
      } else if (n == 0) {
        peer_eof = true;
        break;
      } else {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;  // ET drained socket read buffer
        }
        CloseConnection(fd);
        return;
      }
    }

    for (Frame& frame : decoded_frames) {
      ProcessFrame(conn, frame);
      if (FindConnectionById(conn_id) == nullptr) {
        return;
      }
    }

    if (peer_eof) {
      if (conn.inflight_requests == 0 && conn.write_queue.empty()) {
        CloseConnection(fd);
      } else {
        conn.close_after_write = true;
        uint32_t ev = EPOLLET;
        if (conn.epollout_armed) {
          ev |= EPOLLOUT;
        }
        if (!ModEpoll(fd, conn.conn_id, ev)) {
          CloseConnection(fd);
          return;
        }
        if (!FlushWriteQueue(conn) ||
            (conn.inflight_requests == 0 && conn.write_queue.empty())) {
          CloseConnection(fd);
        }
      }
    }
  }

  void SendInferError(Connection& conn, uint32_t seq_id, StatusCode status,
                      const std::string& msg) {
    InferResult err_res;
    err_res.seq_id = seq_id;
    err_res.status = status;
    err_res.error_msg = msg;
    auto body = EncodeInferResponseBody(err_res);
    auto resp = EncodeFrame(MsgType::kInferResponse, seq_id, body);
    QueueFrameOnConnection(conn, std::move(resp));
  }

  void SubmitInferRequest(Connection& conn, uint32_t seq_id, InferRequest req) {
    auto sink = sink_;
    const uint64_t conn_id = conn.conn_id;
    auto responded = std::make_shared<std::atomic<bool>>(false);

    ++conn.inflight_requests;
    const StatusCode rc = scheduler_.SubmitAsync(
        std::move(req), [sink, conn_id, seq_id, responded](InferResult res) {
          if (responded->exchange(true, std::memory_order_acq_rel)) {
            return;
          }
          res.seq_id = seq_id;
          auto body = EncodeInferResponseBody(res);
          auto encoded = EncodeFrame(MsgType::kInferResponse, seq_id, body);
          PushResponseToSink(*sink, conn_id, std::move(encoded));
        });

    // Handle implementations where SubmitAsync returns an error without
    // synchronously invoking the completion callback.
    if (rc != StatusCode::kOk &&
        !responded->exchange(true, std::memory_order_acq_rel)) {
      if (conn.inflight_requests > 0) {
        --conn.inflight_requests;
      }
      SendInferError(conn, seq_id, rc, StatusCodeToString(rc));
    }
  }

  void ProcessFrame(Connection& conn, Frame& frame) {
    if (frame.type == MsgType::kPing) {
      auto pong = EncodeFrame(MsgType::kPong, frame.seq_id, frame.body);
      QueueFrameOnConnection(conn, std::move(pong));
      return;
    }

    if (frame.type == MsgType::kInferRequest) {
      InferRequest req;
      if (!DecodeInferRequestBody(
              frame.body.empty() ? nullptr : frame.body.data(),
              frame.body.size(), frame.seq_id, &req)) {
        SendInferError(conn, frame.seq_id, StatusCode::kProtocolError,
                       "Failed to decode InferRequest payload");
        return;
      }

      req.seq_id = frame.seq_id;
      req.enqueue_time = std::chrono::steady_clock::now();

      // Copy request payload into the scheduler's preallocated BufferPool.
      auto pool = scheduler_.buffer_pool();
      if (pool && !req.owned_payload.empty()) {
        PooledBufferPtr pooled = pool->Acquire(req.owned_payload.size());
        if (pooled && pooled->data != nullptr &&
            pooled->capacity >= req.owned_payload.size()) {
          std::memcpy(pooled->data, req.owned_payload.data(),
                      req.owned_payload.size());
          pooled->size = req.owned_payload.size();
          req.pooled_payload = std::move(pooled);
          std::vector<uint8_t>().swap(req.owned_payload);
        }
      }

      SubmitInferRequest(conn, frame.seq_id, std::move(req));
      return;
    }

    if (frame.type == MsgType::kShmInferRequest) {
      if (conn.is_tcp) {
        SendInferError(
            conn, frame.seq_id, StatusCode::kNotSupported,
            "SHM zero-copy inference is only supported over AF_UNIX UDS");
        return;
      }
      if (!shm_arena_ || !shm_arena_->valid()) {
        SendInferError(conn, frame.seq_id, StatusCode::kNotSupported,
                       "Server POSIX SHM arena is not enabled");
        return;
      }

      ShmInferDescriptor desc{};
      if (!DecodeShmInferRequestBody(
              frame.body.empty() ? nullptr : frame.body.data(),
              frame.body.size(), &desc)) {
        SendInferError(conn, frame.seq_id, StatusCode::kProtocolError,
                       "Failed to decode ShmInferDescriptor payload");
        return;
      }

      if (desc.generation != shm_arena_->generation()) {
        SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                       "SHM generation mismatch");
        return;
      }

      if (desc.slot_id >= shm_arena_->num_slots()) {
        SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                       "SHM slot_id out of range");
        return;
      }

      if (!shm_arena_->IsSlotAllocated(desc.slot_id)) {
        SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                       "SHM slot is not allocated");
        return;
      }

      if (desc.data_bytes > shm_arena_->slot_bytes()) {
        shm_arena_->ReleaseSlot(desc.slot_id);
        SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                       "SHM data_bytes exceeds slot capacity");
        return;
      }

      const uint64_t pixels = static_cast<uint64_t>(desc.width) *
                              static_cast<uint64_t>(desc.height);
      uint64_t expected_bytes = 0;
      if (desc.format == PixelFormat::kBgr888 ||
          desc.format == PixelFormat::kRgb888) {
        if (desc.channels != 3) {
          shm_arena_->ReleaseSlot(desc.slot_id);
          SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                         "BGR888/RGB888 requires 3 channels");
          return;
        }
        expected_bytes = pixels * 3ULL;
      } else if (desc.format == PixelFormat::kRawNchwFp32) {
        expected_bytes =
            pixels * static_cast<uint64_t>(desc.channels) * sizeof(float);
      } else {
        shm_arena_->ReleaseSlot(desc.slot_id);
        SendInferError(conn, frame.seq_id, StatusCode::kInvalidArg,
                       "Unsupported pixel format in SHM request");
        return;
      }

      if (static_cast<uint64_t>(desc.data_bytes) != expected_bytes) {
        shm_arena_->ReleaseSlot(desc.slot_id);
        SendInferError(
            conn, frame.seq_id, StatusCode::kInvalidArg,
            "SHM data_bytes does not match image dimensions and format");
        return;
      }

      PooledBufferPtr shm_buf =
          shm_arena_->WrapAllocatedSlot(desc.slot_id, desc.data_bytes);
      if (!shm_buf) {
        shm_arena_->ReleaseSlot(desc.slot_id);
        SendInferError(conn, frame.seq_id, StatusCode::kBackendError,
                       "Failed to wrap SHM slot");
        return;
      }

      InferRequest req;
      req.seq_id = frame.seq_id;
      req.width = desc.width;
      req.height = desc.height;
      req.channels = desc.channels;
      req.format = desc.format;
      req.pooled_payload = std::move(shm_buf);
      req.enqueue_time = std::chrono::steady_clock::now();

      SubmitInferRequest(conn, frame.seq_id, std::move(req));
      return;
    }

    const std::string err_txt = "Unsupported message type";
    auto err_frame = EncodeFrame(
        MsgType::kError, frame.seq_id,
        reinterpret_cast<const uint8_t*>(err_txt.data()), err_txt.size());
    QueueFrameOnConnection(conn, std::move(err_frame));
  }

  void DrainPendingResponses() {
    std::deque<PendingResponse> local_queue;
    {
      std::lock_guard<std::mutex> lock(sink_->mu);
      local_queue.swap(sink_->queue);
    }

    for (auto& item : local_queue) {
      Connection* conn = FindConnectionById(item.conn_id);
      if (conn == nullptr) {
        continue;  // Client already disconnected
      }
      if (conn->inflight_requests > 0) {
        --conn->inflight_requests;
      }
      QueueFrameOnConnection(*conn, std::move(item.encoded_frame));
    }
  }

  void QueueFrameOnConnection(Connection& conn,
                              std::vector<uint8_t> frame_bytes) {
    if (frame_bytes.empty()) {
      return;
    }
    const bool try_flush_now =
        conn.write_queue.empty() || !conn.epollout_armed;
    conn.write_queue.push_back(std::move(frame_bytes));
    if (try_flush_now) {
      const int fd = conn.fd;
      if (!FlushWriteQueue(conn)) {
        CloseConnection(fd);
        return;
      }
      if (conn.close_after_write && conn.inflight_requests == 0 &&
          conn.write_queue.empty()) {
        CloseConnection(fd);
      }
    }
  }

  void HandleClientWrite(uint64_t conn_id) {
    Connection* conn_ptr = FindConnectionById(conn_id);
    if (conn_ptr == nullptr) {
      return;
    }
    Connection& conn = *conn_ptr;
    const int fd = conn.fd;
    if (!FlushWriteQueue(conn)) {
      CloseConnection(fd);
      return;
    }
    if (conn.close_after_write && conn.inflight_requests == 0 &&
        conn.write_queue.empty()) {
      CloseConnection(fd);
    }
  }

  bool FlushWriteQueue(Connection& conn) {
    while (!conn.write_queue.empty()) {
      const auto& front = conn.write_queue.front();
      if (conn.write_offset >= front.size()) {
        conn.write_queue.pop_front();
        conn.write_offset = 0;
        continue;
      }

      const uint8_t* ptr = front.data() + conn.write_offset;
      const size_t remaining = front.size() - conn.write_offset;
      const ssize_t n = ::send(conn.fd, ptr, remaining, MSG_NOSIGNAL);
      if (n > 0) {
        conn.write_offset += static_cast<size_t>(n);
        conn.last_active = std::chrono::steady_clock::now();
        if (conn.write_offset >= front.size()) {
          conn.write_queue.pop_front();
          conn.write_offset = 0;
        }
      } else if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          if (!conn.epollout_armed) {
            uint32_t ev = EPOLLET | EPOLLOUT;
            if (!conn.close_after_write) {
              ev |= EPOLLIN;
#ifdef EPOLLRDHUP
              ev |= EPOLLRDHUP;
#endif
            }
            if (!ModEpoll(conn.fd, conn.conn_id, ev)) {
              return false;
            }
            conn.epollout_armed = true;
          }
          return true;
        }
        return false;  // EPIPE / ECONNRESET / etc.
      } else {
        return false;
      }
    }

    // Disarm EPOLLOUT once write queue is completely drained.
    if (conn.epollout_armed) {
      if (!conn.close_after_write) {
        uint32_t ev = EPOLLIN | EPOLLET;
#ifdef EPOLLRDHUP
        ev |= EPOLLRDHUP;
#endif
        if (!ModEpoll(conn.fd, conn.conn_id, ev)) {
          return false;
        }
      } else if (conn.inflight_requests > 0) {
        // Still waiting on in-flight responses after peer FIN: disarm EPOLLOUT
        // in the kernel while keeping EPOLLIN/EPOLLRDHUP disabled.
        if (!ModEpoll(conn.fd, conn.conn_id, EPOLLET)) {
          return false;
        }
      }
      conn.epollout_armed = false;
    }
    return true;
  }

  void SweepIdleConnections(std::chrono::steady_clock::time_point now) {
    const auto timeout = std::chrono::seconds(cfg_.idle_timeout_sec);
    std::vector<int> expired_fds;
    for (const auto& kv : connections_) {
      if (now - kv.second->last_active >= timeout) {
        expired_fds.push_back(kv.first);
      }
    }
    for (int fd : expired_fds) {
      EI_LOG_DEBUG("Closing idle connection fd=" << fd);
      CloseConnection(fd);
    }
  }

  void CloseConnection(int fd) {
    auto it = connections_.find(fd);
    if (it == connections_.end()) {
      return;
    }
    id_to_fd_.erase(it->second->conn_id);
    DelEpoll(fd);
    ::close(fd);
    connections_.erase(it);
    active_connections_.store(connections_.size(), std::memory_order_release);
    RearmStalledListeners();
  }

  void CloseAllConnections() {
    for (auto& kv : connections_) {
      DelEpoll(kv.first);
      ::close(kv.first);
    }
    connections_.clear();
    id_to_fd_.clear();
    active_connections_.store(0, std::memory_order_release);
  }

  void Cleanup() noexcept {
    CloseAllConnections();

    // Prevent any worker threads from writing to response_efd_ before closing.
    if (sink_) {
      std::lock_guard<std::mutex> lock(sink_->mu);
      sink_->alive.store(false, std::memory_order_release);
      sink_->response_efd.store(-1, std::memory_order_release);
      sink_->queue.clear();
    }

    DelEpoll(tcp_listen_fd_);
    CloseFd(tcp_listen_fd_);

    DelEpoll(uds_listen_fd_);
    CloseFd(uds_listen_fd_);
    if (uds_bound_ && !cfg_.uds_path.empty()) {
      (void)::unlink(cfg_.uds_path.c_str());
      uds_bound_ = false;
    }

    DelEpoll(response_efd_);
    CloseFd(response_efd_);

    const int sfd = stop_efd_.exchange(-1, std::memory_order_acq_rel);
    if (sfd >= 0) {
      DelEpoll(sfd);
      ::close(sfd);
    }

    CloseFd(idle_fd_);
    CloseFd(epoll_fd_);
    shm_arena_.reset();
    tcp_accept_stalled_ = false;
    uds_accept_stalled_ = false;
    has_logged_fd_exhausted_ = false;
    initialized_ = false;
  }

  ServerConfig cfg_;
  InferScheduler& scheduler_;
  std::shared_ptr<ResponseSink> sink_;
  std::shared_ptr<ShmArena> shm_arena_;

  bool initialized_ = false;
  bool uds_bound_ = false;
  bool tcp_accept_stalled_ = false;
  bool uds_accept_stalled_ = false;
  bool has_logged_fd_exhausted_ = false;
  std::chrono::steady_clock::time_point last_fd_exhausted_log_{};
  int epoll_fd_ = -1;
  int idle_fd_ = -1;
  int tcp_listen_fd_ = -1;
  int uds_listen_fd_ = -1;
  int response_efd_ = -1;
  std::atomic<int> stop_efd_{-1};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint16_t> bound_tcp_port_{0};
  std::atomic<size_t> active_connections_{0};

  uint64_t next_conn_id_ = kFirstClientConnId;
  std::unordered_map<int, std::unique_ptr<Connection>> connections_;
  std::unordered_map<uint64_t, int> id_to_fd_;
};

}  // namespace

std::unique_ptr<IpcNetServer> CreatePlatformServer(const ServerConfig& cfg,
                                                   InferScheduler& scheduler) {
  return std::make_unique<EpollIpcServer>(cfg, scheduler);
}

}  // namespace edge_infer

#endif  // defined(__linux__)
