#if defined(_WIN32)

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "edge_infer/server.hpp"

#include <algorithm>
#include <atomic>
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

namespace edge_infer {
namespace {

constexpr int kPollTimeoutMs = 50;
constexpr int kIdleSweepIntervalMs = 500;
constexpr size_t kReadChunkBytes = 16384;
constexpr size_t kMaxSendChunkBytes = 65536;

class WsaScope {
 public:
  WsaScope() = default;
  ~WsaScope() { Reset(); }

  WsaScope(const WsaScope&) = delete;
  WsaScope& operator=(const WsaScope&) = delete;

  bool Init() {
    if (initialized_) {
      return true;
    }
    WSADATA wsa_data{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
      return false;
    }
    initialized_ = true;
    return true;
  }

  void Reset() noexcept {
    if (initialized_) {
      ::WSACleanup();
      initialized_ = false;
    }
  }

 private:
  bool initialized_ = false;
};

void CloseSocket(SOCKET& s) noexcept {
  if (s != INVALID_SOCKET) {
    ::closesocket(s);
    s = INVALID_SOCKET;
  }
}

bool SetNonBlocking(SOCKET s) noexcept {
  u_long nonblock = 1;
  return ::ioctlsocket(s, FIONBIO, &nonblock) == 0;
}

void DisableNagle(SOCKET s) noexcept {
  BOOL flag = TRUE;
  (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                     reinterpret_cast<const char*>(&flag), sizeof(flag));
}

// Creates a loopback TCP socket pair so worker threads and RequestStop() can
// wake WSAPoll immediately without waiting for poll timeout.
bool CreateLoopbackWakePair(SOCKET& read_sock, SOCKET& write_sock) noexcept {
  read_sock = INVALID_SOCKET;
  write_sock = INVALID_SOCKET;

  SOCKET listener = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (listener == INVALID_SOCKET) {
    return false;
  }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;

  if (::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listener, 1) != 0) {
    ::closesocket(listener);
    return false;
  }

  sockaddr_in bound{};
  int bound_len = sizeof(bound);
  if (::getsockname(listener, reinterpret_cast<sockaddr*>(&bound),
                    &bound_len) != 0) {
    ::closesocket(listener);
    return false;
  }

  SOCKET writer = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (writer == INVALID_SOCKET) {
    ::closesocket(listener);
    return false;
  }

  if (::connect(writer, reinterpret_cast<sockaddr*>(&bound), sizeof(bound)) !=
      0) {
    ::closesocket(writer);
    ::closesocket(listener);
    return false;
  }

  SOCKET reader = ::accept(listener, nullptr, nullptr);
  ::closesocket(listener);
  if (reader == INVALID_SOCKET) {
    ::closesocket(writer);
    return false;
  }

  if (!SetNonBlocking(reader) || !SetNonBlocking(writer)) {
    ::closesocket(reader);
    ::closesocket(writer);
    return false;
  }
  DisableNagle(reader);
  DisableNagle(writer);

  read_sock = reader;
  write_sock = writer;
  return true;
}

struct PendingResponse {
  uint64_t conn_id = 0;
  std::vector<uint8_t> encoded_frame;
};

struct ResponseSink {
  std::mutex mu;
  std::deque<PendingResponse> queue;
  SOCKET wake_write_sock = INVALID_SOCKET;
  std::atomic<bool> wake_pending{false};
  std::atomic<bool> alive{true};
};

void SignalWakeupLocked(ResponseSink& sink) noexcept {
  if (sink.wake_write_sock == INVALID_SOCKET) {
    return;
  }
  if (!sink.wake_pending.exchange(true, std::memory_order_acq_rel)) {
    const char byte = 1;
    (void)::send(sink.wake_write_sock, &byte, 1, 0);
  }
}

void PushResponseToSink(ResponseSink& sink, uint64_t conn_id,
                        std::vector<uint8_t> encoded_frame) {
  std::lock_guard<std::mutex> lock(sink.mu);
  if (!sink.alive.load(std::memory_order_acquire)) {
    return;
  }
  sink.queue.push_back(PendingResponse{conn_id, std::move(encoded_frame)});
  SignalWakeupLocked(sink);
}

class WinIpcServer final : public IpcNetServer {
 public:
  WinIpcServer(const ServerConfig& cfg, InferScheduler& scheduler)
      : cfg_(cfg),
        scheduler_(scheduler),
        sink_(std::make_shared<ResponseSink>()) {}

  ~WinIpcServer() override { Cleanup(); }

  WinIpcServer(const WinIpcServer&) = delete;
  WinIpcServer& operator=(const WinIpcServer&) = delete;

  StatusCode Init() override {
    if (initialized_) {
      return StatusCode::kOk;
    }

    if (cfg_.enable_uds) {
      EI_LOG_INFO("WinIpcServer: Unix Domain Socket ("
                  << cfg_.uds_path << ") is ignored on Windows");
    }

    if (!cfg_.enable_tcp) {
      EI_LOG_ERROR("WinIpcServer: TCP listener must be enabled on Windows");
      return StatusCode::kInvalidArg;
    }

    if (!wsa_.Init()) {
      EI_LOG_ERROR("WSAStartup failed: " << ::WSAGetLastError());
      return StatusCode::kBackendError;
    }

    SOCKET wake_w = INVALID_SOCKET;
    if (CreateLoopbackWakePair(wake_read_sock_, wake_w)) {
      std::lock_guard<std::mutex> lock(sink_->mu);
      sink_->wake_write_sock = wake_w;
      sink_->wake_pending.store(false, std::memory_order_release);
      sink_->alive.store(true, std::memory_order_release);
    } else {
      EI_LOG_WARN(
          "WinIpcServer: loopback wakeup socket unavailable; falling back to "
          "timed WSAPoll");
      std::lock_guard<std::mutex> lock(sink_->mu);
      sink_->wake_write_sock = INVALID_SOCKET;
      sink_->alive.store(true, std::memory_order_release);
    }

    tcp_listen_sock_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (tcp_listen_sock_ == INVALID_SOCKET) {
      EI_LOG_ERROR("socket(AF_INET) failed: " << ::WSAGetLastError());
      Cleanup();
      return StatusCode::kBackendError;
    }

    BOOL reuse = TRUE;
    if (::setsockopt(tcp_listen_sock_, SOL_SOCKET, SO_REUSEADDR,
                     reinterpret_cast<const char*>(&reuse),
                     sizeof(reuse)) != 0) {
      EI_LOG_WARN("setsockopt(SO_REUSEADDR) failed: " << ::WSAGetLastError());
    }

    if (!SetNonBlocking(tcp_listen_sock_)) {
      EI_LOG_ERROR("ioctlsocket(FIONBIO) failed: " << ::WSAGetLastError());
      Cleanup();
      return StatusCode::kBackendError;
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
        Cleanup();
        return StatusCode::kInvalidArg;
      }
    }

    if (::bind(tcp_listen_sock_, reinterpret_cast<sockaddr*>(&addr),
               sizeof(addr)) != 0) {
      EI_LOG_ERROR("bind(TCP " << cfg_.tcp_host << ":" << cfg_.tcp_port
                               << ") failed: " << ::WSAGetLastError());
      Cleanup();
      return StatusCode::kBackendError;
    }

    if (::listen(tcp_listen_sock_, SOMAXCONN) != 0) {
      EI_LOG_ERROR("listen(TCP) failed: " << ::WSAGetLastError());
      Cleanup();
      return StatusCode::kBackendError;
    }

    sockaddr_in bound{};
    int bound_len = sizeof(bound);
    if (::getsockname(tcp_listen_sock_, reinterpret_cast<sockaddr*>(&bound),
                      &bound_len) == 0) {
      bound_tcp_port_.store(ntohs(bound.sin_port), std::memory_order_release);
    } else {
      bound_tcp_port_.store(cfg_.tcp_port, std::memory_order_release);
    }

    initialized_ = true;
    EI_LOG_INFO("WinIpcServer TCP listening on " << cfg_.tcp_host << ":"
                                                 << bound_tcp_port());
    return StatusCode::kOk;
  }

  void Run() override {
    if (!initialized_ || tcp_listen_sock_ == INVALID_SOCKET) {
      EI_LOG_ERROR("WinIpcServer::Run called before successful Init()");
      return;
    }

    std::vector<WSAPOLLFD> poll_fds;
    auto last_sweep = std::chrono::steady_clock::now();

    while (!stop_requested_.load(std::memory_order_acquire)) {
      // Drain responses queued before entering WSAPoll.
      DrainPendingResponses();
      if (stop_requested_.load(std::memory_order_acquire)) {
        break;
      }

      poll_fds.clear();
      poll_fds.reserve(connections_.size() + 2);

      WSAPOLLFD listen_pfd{};
      listen_pfd.fd = tcp_listen_sock_;
      listen_pfd.events = POLLRDNORM;
      poll_fds.push_back(listen_pfd);

      if (wake_read_sock_ != INVALID_SOCKET) {
        WSAPOLLFD wake_pfd{};
        wake_pfd.fd = wake_read_sock_;
        wake_pfd.events = POLLRDNORM;
        poll_fds.push_back(wake_pfd);
      }

      for (const auto& kv : connections_) {
        WSAPOLLFD cfd{};
        cfd.fd = kv.first;
        cfd.events = 0;
        if (!kv.second->close_after_write) {
          cfd.events |= POLLRDNORM;
        }
        if (!kv.second->write_queue.empty()) {
          cfd.events |= POLLWRNORM;
        }
        poll_fds.push_back(cfd);
      }

      const int ready = ::WSAPoll(
          poll_fds.data(), static_cast<ULONG>(poll_fds.size()), kPollTimeoutMs);
      if (ready == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        if (err == WSAEINTR) {
          continue;
        }
        EI_LOG_ERROR("WSAPoll failed: " << err);
        break;
      }

      if (ready > 0) {
        for (const WSAPOLLFD& pfd : poll_fds) {
          if (pfd.revents == 0) {
            continue;
          }

          if (pfd.fd == tcp_listen_sock_) {
            if ((pfd.revents & POLLRDNORM) != 0) {
              AcceptLoop();
            }
            continue;
          }

          if (pfd.fd == wake_read_sock_) {
            DrainWakeSocket();
            DrainPendingResponses();
            continue;
          }

          if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
            CloseConnection(pfd.fd);
            continue;
          }

          if ((pfd.revents & (POLLRDNORM | POLLHUP)) != 0) {
            HandleClientRead(pfd.fd);
          }

          if ((pfd.revents & POLLWRNORM) != 0) {
            HandleClientWrite(pfd.fd);
          }
        }
      }

      const auto now = std::chrono::steady_clock::now();
      if (cfg_.idle_timeout_sec > 0 &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                last_sweep)
                  .count() >= kIdleSweepIntervalMs) {
        SweepIdleConnections(now);
        last_sweep = now;
      }
    }

    CloseAllConnections();
    EI_LOG_INFO("WinIpcServer event loop exited cleanly");
  }

  void RequestStop() override {
    stop_requested_.store(true, std::memory_order_release);
    if (sink_) {
      std::unique_lock<std::mutex> lock(sink_->mu, std::try_to_lock);
      if (lock.owns_lock() && sink_->alive.load(std::memory_order_acquire)) {
        SignalWakeupLocked(*sink_);
      }
    }
  }

  uint16_t bound_tcp_port() const override {
    return bound_tcp_port_.load(std::memory_order_acquire);
  }

  size_t active_connections() const override {
    return active_connections_.load(std::memory_order_acquire);
  }

 private:
  struct Connection {
    SOCKET sock = INVALID_SOCKET;
    uint64_t conn_id = 0;
    bool close_after_write = false;
    size_t inflight_requests = 0;
    FrameDecoder decoder;
    std::deque<std::vector<uint8_t>> write_queue;
    size_t write_offset = 0;
    std::chrono::steady_clock::time_point last_active{};
  };

  void DrainWakeSocket() noexcept {
    if (wake_read_sock_ == INVALID_SOCKET) {
      return;
    }
    char buf[64];
    for (;;) {
      const int n = ::recv(wake_read_sock_, buf, sizeof(buf), 0);
      if (n <= 0) {
        break;
      }
    }
  }

  void AcceptLoop() {
    for (;;) {
      sockaddr_storage peer{};
      int peer_len = sizeof(peer);
      SOCKET client_sock =
          ::accept(tcp_listen_sock_, reinterpret_cast<sockaddr*>(&peer),
                   &peer_len);
      if (client_sock == INVALID_SOCKET) {
        const int err = ::WSAGetLastError();
        if (err == WSAEWOULDBLOCK || err == WSAEINTR) {
          break;
        }
        EI_LOG_WARN("accept failed: " << err);
        break;
      }

      if (cfg_.max_connections > 0 &&
          connections_.size() >= cfg_.max_connections) {
        EI_LOG_WARN("Connection limit (" << cfg_.max_connections
                                         << ") reached; rejecting client");
        ::closesocket(client_sock);
        continue;
      }

      if (!SetNonBlocking(client_sock)) {
        ::closesocket(client_sock);
        continue;
      }
      DisableNagle(client_sock);

      auto conn = std::make_unique<Connection>();
      conn->sock = client_sock;
      conn->conn_id = next_conn_id_++;
      conn->last_active = std::chrono::steady_clock::now();

      id_to_sock_[conn->conn_id] = client_sock;
      connections_[client_sock] = std::move(conn);
      active_connections_.store(connections_.size(), std::memory_order_release);
    }
  }

  void HandleClientRead(SOCKET sock) {
    auto it = connections_.find(sock);
    if (it == connections_.end()) {
      return;
    }
    Connection& conn = *it->second;

    uint8_t read_buf[kReadChunkBytes];
    std::vector<Frame> decoded_frames;
    bool peer_eof = false;

    for (;;) {
      const int n = ::recv(sock, reinterpret_cast<char*>(read_buf),
                           static_cast<int>(sizeof(read_buf)), 0);
      if (n > 0) {
        conn.last_active = std::chrono::steady_clock::now();
        conn.decoder.Feed(read_buf, static_cast<size_t>(n), decoded_frames);
      } else if (n == 0) {
        peer_eof = true;
        break;
      } else {
        const int err = ::WSAGetLastError();
        if (err == WSAEINTR) {
          continue;
        }
        if (err == WSAEWOULDBLOCK) {
          break;
        }
        CloseConnection(sock);
        return;
      }
    }

    for (Frame& frame : decoded_frames) {
      ProcessFrame(conn, frame);
      if (connections_.find(sock) == connections_.end()) {
        return;
      }
    }

    if (peer_eof) {
      if (conn.inflight_requests == 0 && conn.write_queue.empty()) {
        CloseConnection(sock);
      } else {
        conn.close_after_write = true;
        if (!FlushWriteQueue(conn) ||
            (conn.inflight_requests == 0 && conn.write_queue.empty())) {
          CloseConnection(sock);
        }
      }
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
        InferResult err_res;
        err_res.seq_id = frame.seq_id;
        err_res.status = StatusCode::kProtocolError;
        err_res.error_msg = "Failed to decode InferRequest payload";
        auto body = EncodeInferResponseBody(err_res);
        auto resp = EncodeFrame(MsgType::kInferResponse, frame.seq_id, body);
        QueueFrameOnConnection(conn, std::move(resp));
        return;
      }

      req.seq_id = frame.seq_id;
      req.enqueue_time = std::chrono::steady_clock::now();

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

      auto sink = sink_;
      const uint64_t conn_id = conn.conn_id;
      const uint32_t seq_id = frame.seq_id;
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

      if (rc != StatusCode::kOk &&
          !responded->exchange(true, std::memory_order_acq_rel)) {
        if (conn.inflight_requests > 0) {
          --conn.inflight_requests;
        }
        InferResult err_res;
        err_res.seq_id = seq_id;
        err_res.status = rc;
        err_res.error_msg = StatusCodeToString(rc);
        auto body = EncodeInferResponseBody(err_res);
        auto encoded = EncodeFrame(MsgType::kInferResponse, seq_id, body);
        QueueFrameOnConnection(conn, std::move(encoded));
      }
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
      sink_->wake_pending.store(false, std::memory_order_release);
    }

    for (auto& item : local_queue) {
      auto id_it = id_to_sock_.find(item.conn_id);
      if (id_it == id_to_sock_.end()) {
        continue;
      }
      auto conn_it = connections_.find(id_it->second);
      if (conn_it == connections_.end()) {
        continue;
      }
      Connection& conn = *conn_it->second;
      if (conn.inflight_requests > 0) {
        --conn.inflight_requests;
      }
      QueueFrameOnConnection(conn, std::move(item.encoded_frame));
    }
  }

  void QueueFrameOnConnection(Connection& conn,
                              std::vector<uint8_t> frame_bytes) {
    if (frame_bytes.empty()) {
      return;
    }
    const bool was_empty = conn.write_queue.empty();
    conn.write_queue.push_back(std::move(frame_bytes));
    if (was_empty) {
      const SOCKET sock = conn.sock;
      if (!FlushWriteQueue(conn)) {
        CloseConnection(sock);
        return;
      }
      if (conn.close_after_write && conn.inflight_requests == 0 &&
          conn.write_queue.empty()) {
        CloseConnection(sock);
      }
    }
  }

  void HandleClientWrite(SOCKET sock) {
    auto it = connections_.find(sock);
    if (it == connections_.end()) {
      return;
    }
    Connection& conn = *it->second;
    if (!FlushWriteQueue(conn)) {
      CloseConnection(sock);
      return;
    }
    if (conn.close_after_write && conn.inflight_requests == 0 &&
        conn.write_queue.empty()) {
      CloseConnection(sock);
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

      const char* ptr =
          reinterpret_cast<const char*>(front.data() + conn.write_offset);
      const size_t remaining = front.size() - conn.write_offset;
      const int chunk =
          static_cast<int>(std::min<size_t>(remaining, kMaxSendChunkBytes));

      const int n = ::send(conn.sock, ptr, chunk, 0);
      if (n > 0) {
        conn.write_offset += static_cast<size_t>(n);
        conn.last_active = std::chrono::steady_clock::now();
        if (conn.write_offset >= front.size()) {
          conn.write_queue.pop_front();
          conn.write_offset = 0;
        }
      } else if (n == SOCKET_ERROR) {
        const int err = ::WSAGetLastError();
        if (err == WSAEINTR) {
          continue;
        }
        if (err == WSAEWOULDBLOCK) {
          return true;
        }
        return false;
      } else {
        return false;
      }
    }
    return true;
  }

  void SweepIdleConnections(std::chrono::steady_clock::time_point now) {
    const auto timeout = std::chrono::seconds(cfg_.idle_timeout_sec);
    std::vector<SOCKET> expired;
    for (const auto& kv : connections_) {
      if (now - kv.second->last_active >= timeout) {
        expired.push_back(kv.first);
      }
    }
    for (SOCKET s : expired) {
      EI_LOG_DEBUG("Closing idle Windows client socket");
      CloseConnection(s);
    }
  }

  void CloseConnection(SOCKET sock) {
    auto it = connections_.find(sock);
    if (it == connections_.end()) {
      return;
    }
    id_to_sock_.erase(it->second->conn_id);
    ::closesocket(sock);
    connections_.erase(it);
    active_connections_.store(connections_.size(), std::memory_order_release);
  }

  void CloseAllConnections() {
    for (auto& kv : connections_) {
      ::closesocket(kv.first);
    }
    connections_.clear();
    id_to_sock_.clear();
    active_connections_.store(0, std::memory_order_release);
  }

  void Cleanup() noexcept {
    CloseAllConnections();

    if (sink_) {
      std::lock_guard<std::mutex> lock(sink_->mu);
      sink_->alive.store(false, std::memory_order_release);
      CloseSocket(sink_->wake_write_sock);
      sink_->queue.clear();
    }

    CloseSocket(wake_read_sock_);
    CloseSocket(tcp_listen_sock_);
    wsa_.Reset();
    initialized_ = false;
  }

  // Declared first so Winsock cleans up only after sockets are closed.
  WsaScope wsa_;
  ServerConfig cfg_;
  InferScheduler& scheduler_;
  std::shared_ptr<ResponseSink> sink_;

  bool initialized_ = false;
  SOCKET tcp_listen_sock_ = INVALID_SOCKET;
  SOCKET wake_read_sock_ = INVALID_SOCKET;
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint16_t> bound_tcp_port_{0};
  std::atomic<size_t> active_connections_{0};

  uint64_t next_conn_id_ = 1;
  std::unordered_map<SOCKET, std::unique_ptr<Connection>> connections_;
  std::unordered_map<uint64_t, SOCKET> id_to_sock_;
};

}  // namespace

std::unique_ptr<IpcNetServer> CreatePlatformServer(const ServerConfig& cfg,
                                                   InferScheduler& scheduler) {
  return std::make_unique<WinIpcServer>(cfg, scheduler);
}

}  // namespace edge_infer

#endif  // defined(_WIN32)
