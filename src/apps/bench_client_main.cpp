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
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <sys/un.h>
#include <unistd.h>
#include <csignal>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "edge_infer/protocol.hpp"
#include "edge_infer/shm_pool.hpp"
#include "edge_infer/types.hpp"

namespace {

constexpr int kSocketTimeoutMs = 10000;
constexpr size_t kRecvChunkBytes = 16384;

#if defined(_WIN32)
class WsaGuard {
 public:
  bool Init() {
    WSADATA data{};
    ok_ = (::WSAStartup(MAKEWORD(2, 2), &data) == 0);
    return ok_;
  }
  ~WsaGuard() {
    if (ok_) {
      ::WSACleanup();
    }
  }

 private:
  bool ok_ = false;
};
#endif

class ClientSocket {
 public:
  ClientSocket() = default;
  ~ClientSocket() { Close(); }

  ClientSocket(const ClientSocket&) = delete;
  ClientSocket& operator=(const ClientSocket&) = delete;

  bool ConnectTcp(const std::string& host, uint16_t port,
                  std::string& err_out) {
    Close();

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    const int gai_rc =
        ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai_rc != 0 || res == nullptr) {
      err_out = "getaddrinfo failed for " + host + ":" + port_str;
      return false;
    }

    bool connected = false;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
#if defined(_WIN32)
      SOCKET s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
      if (s == INVALID_SOCKET) {
        continue;
      }
      ConfigureSocket(s, /*is_tcp=*/true);
      if (::connect(s, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0) {
        sock_ = s;
        connected = true;
        break;
      }
      ::closesocket(s);
#else
      int s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
      if (s < 0) {
        continue;
      }
      ConfigureSocket(s, /*is_tcp=*/true);
      int rc = 0;
      do {
        rc = ::connect(s, rp->ai_addr, rp->ai_addrlen);
      } while (rc < 0 && errno == EINTR);
      if (rc == 0) {
        sock_ = s;
        connected = true;
        break;
      }
      ::close(s);
#endif
    }

    ::freeaddrinfo(res);
    if (!connected) {
      err_out = "TCP connect failed to " + host + ":" + port_str;
    }
    return connected;
  }

  bool ConnectUds(const std::string& path, std::string& err_out) {
    Close();
#if defined(_WIN32)
    (void)path;
    err_out = "Unix Domain Socket (--uds) is not supported on Windows";
    return false;
#else
    sockaddr_un addr{};
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) {
      err_out = "Invalid UDS path: " + path;
      return false;
    }

    int s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) {
      err_out = std::string("socket(AF_UNIX) failed: ") + std::strerror(errno);
      return false;
    }
    ConfigureSocket(s, /*is_tcp=*/false);

    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);

    int rc = 0;
    do {
      rc = ::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    } while (rc < 0 && errno == EINTR);

    if (rc < 0) {
      err_out = std::string("connect(AF_UNIX ") + path +
                ") failed: " + std::strerror(errno);
      ::close(s);
      return false;
    }

    sock_ = s;
    return true;
#endif
  }

  bool SendAll(const uint8_t* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#if defined(_WIN32)
      const int chunk = static_cast<int>(
          std::min<size_t>(len - sent, static_cast<size_t>(65536)));
      const int n =
          ::send(sock_, reinterpret_cast<const char*>(data + sent), chunk, 0);
      if (n <= 0) {
        if (n == SOCKET_ERROR && ::WSAGetLastError() == WSAEINTR) {
          continue;
        }
        return false;
      }
      sent += static_cast<size_t>(n);
#else
      int flags = 0;
#ifdef MSG_NOSIGNAL
      flags = MSG_NOSIGNAL;
#endif
      const ssize_t n = ::send(sock_, data + sent, len - sent, flags);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return false;
      }
      if (n == 0) {
        return false;
      }
      sent += static_cast<size_t>(n);
#endif
    }
    return true;
  }

  // Returns >0 bytes received, 0 on EOF, <0 on error/timeout.
  int64_t RecvSome(uint8_t* buf, size_t cap) {
#if defined(_WIN32)
    for (;;) {
      const int chunk = static_cast<int>(
          std::min<size_t>(cap, static_cast<size_t>(65536)));
      const int n = ::recv(sock_, reinterpret_cast<char*>(buf), chunk, 0);
      if (n == SOCKET_ERROR) {
        if (::WSAGetLastError() == WSAEINTR) {
          continue;
        }
        return -1;
      }
      return static_cast<int64_t>(n);
    }
#else
    for (;;) {
      const ssize_t n = ::recv(sock_, buf, cap, 0);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        return -1;
      }
      return static_cast<int64_t>(n);
    }
#endif
  }

  void Close() noexcept {
#if defined(_WIN32)
    if (sock_ != INVALID_SOCKET) {
      ::closesocket(sock_);
      sock_ = INVALID_SOCKET;
    }
#else
    if (sock_ >= 0) {
      ::close(sock_);
      sock_ = -1;
    }
#endif
  }

 private:
#if defined(_WIN32)
  static void ConfigureSocket(SOCKET s, bool is_tcp) noexcept {
    if (is_tcp) {
      BOOL flag = TRUE;
      (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                         reinterpret_cast<const char*>(&flag), sizeof(flag));
    }
    DWORD timeout_ms = static_cast<DWORD>(kSocketTimeoutMs);
    (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO,
                       reinterpret_cast<const char*>(&timeout_ms),
                       sizeof(timeout_ms));
    (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO,
                       reinterpret_cast<const char*>(&timeout_ms),
                       sizeof(timeout_ms));
  }
  SOCKET sock_ = INVALID_SOCKET;
#else
  static void ConfigureSocket(int s, bool is_tcp) noexcept {
    if (is_tcp) {
      int flag = 1;
      (void)::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));
    }
    timeval tv{};
    tv.tv_sec = kSocketTimeoutMs / 1000;
    tv.tv_usec = (kSocketTimeoutMs % 1000) * 1000;
    (void)::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  }
  int sock_ = -1;
#endif
};

struct BenchOptions {
  std::string host = "127.0.0.1";
  uint16_t port = 9090;
  std::string uds_path;
  std::string shm_name;
  size_t threads = 4;
  int duration_sec = 5;
  uint64_t requests_per_thread = 0;  // 0 means use duration_sec
  int width = 640;
  int height = 640;
  bool ping_only = false;
  std::string output_json;
  bool show_help = false;
};

void PrintUsage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n\n"
      << "Options:\n"
      << "  --host <ip>           Server TCP host/IP (default: 127.0.0.1)\n"
      << "  --port <port>         Server TCP port (default: 9090)\n"
      << "  --uds <path>          Connect via Unix Domain Socket (Linux only)\n"
      << "  --shm-name <name>     Use POSIX SHM zero-copy arena with --uds (Linux only)\n"
      << "  --threads <N>         Concurrent client threads (default: 4)\n"
      << "  --duration <sec>      Benchmark duration in seconds (default: 5)\n"
      << "  --requests <N>        Fixed request count per thread (overrides "
         "--duration)\n"
      << "  --width <W>           Synthetic frame width (default: 640)\n"
      << "  --height <H>          Synthetic frame height (default: 640)\n"
      << "  --ping-only           Send Ping/Pong control frames instead of "
         "InferRequest\n"
      << "  --output-json <path>  Optional JSON benchmark report output path\n"
      << "  --help                Show this help message\n";
}

bool ParseInt64(const std::string& s, int64_t& out) {
  if (s.empty()) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno == ERANGE || end == s.c_str() || *end != '\0') {
    return false;
  }
  out = static_cast<int64_t>(v);
  return true;
}

bool ParseArgs(int argc, char** argv, BenchOptions& opts,
               std::string& err_msg) {
  auto require_val = [&](int& idx, const std::string& flag,
                         std::string& value) -> bool {
    if (idx + 1 >= argc) {
      err_msg = "Missing value for argument: " + flag;
      return false;
    }
    value = argv[++idx];
    return true;
  };

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    std::string val;

    if (arg == "--help" || arg == "-h") {
      opts.show_help = true;
      return true;
    } else if (arg == "--host") {
      if (!require_val(i, arg, opts.host)) return false;
    } else if (arg == "--port") {
      if (!require_val(i, arg, val)) return false;
      int64_t p = -1;
      if (!ParseInt64(val, p) || p <= 0 || p > 65535) {
        err_msg = "Invalid --port value: " + val;
        return false;
      }
      opts.port = static_cast<uint16_t>(p);
    } else if (arg == "--uds") {
      if (!require_val(i, arg, opts.uds_path)) return false;
    } else if (arg == "--shm-name") {
      if (!require_val(i, arg, opts.shm_name)) return false;
    } else if (arg == "--threads") {
      if (!require_val(i, arg, val)) return false;
      int64_t t = 0;
      if (!ParseInt64(val, t) || t <= 0) {
        err_msg = "Invalid --threads value: " + val;
        return false;
      }
      opts.threads = static_cast<size_t>(t);
    } else if (arg == "--duration") {
      if (!require_val(i, arg, val)) return false;
      int64_t d = 0;
      if (!ParseInt64(val, d) || d <= 0) {
        err_msg = "Invalid --duration value: " + val;
        return false;
      }
      opts.duration_sec = static_cast<int>(d);
    } else if (arg == "--requests") {
      if (!require_val(i, arg, val)) return false;
      int64_t r = 0;
      if (!ParseInt64(val, r) || r <= 0) {
        err_msg = "Invalid --requests value: " + val;
        return false;
      }
      opts.requests_per_thread = static_cast<uint64_t>(r);
    } else if (arg == "--width") {
      if (!require_val(i, arg, val)) return false;
      int64_t w = 0;
      if (!ParseInt64(val, w) || w <= 0) {
        err_msg = "Invalid --width value: " + val;
        return false;
      }
      opts.width = static_cast<int>(w);
    } else if (arg == "--height") {
      if (!require_val(i, arg, val)) return false;
      int64_t h = 0;
      if (!ParseInt64(val, h) || h <= 0) {
        err_msg = "Invalid --height value: " + val;
        return false;
      }
      opts.height = static_cast<int>(h);
    } else if (arg == "--ping-only") {
      opts.ping_only = true;
    } else if (arg == "--output-json") {
      if (!require_val(i, arg, opts.output_json)) return false;
    } else {
      err_msg = "Unknown option: " + arg;
      return false;
    }
  }
  return true;
}

struct ThreadMetrics {
  uint64_t ok_count = 0;
  uint64_t queue_full_count = 0;
  uint64_t error_count = 0;
  bool connected = false;
  std::string connect_error;
  std::vector<double> latencies_ms;
};

double ComputePercentile(const std::vector<double>& sorted, double p) {
  if (sorted.empty()) {
    return 0.0;
  }
  const double rank = std::ceil(p * static_cast<double>(sorted.size()));
  size_t idx = (rank <= 1.0) ? 0 : static_cast<size_t>(rank - 1.0);
  if (idx >= sorted.size()) {
    idx = sorted.size() - 1;
  }
  return sorted[idx];
}

std::string EscapeJsonString(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        out.push_back(c);
        break;
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  BenchOptions opts;
  std::string err_msg;
  if (!ParseArgs(argc, argv, opts, err_msg)) {
    std::cerr << "Error: " << err_msg << "\n\n";
    PrintUsage(argv[0]);
    return 1;
  }
  if (opts.show_help) {
    PrintUsage(argv[0]);
    return 0;
  }

#if defined(_WIN32)
  WsaGuard wsa;
  if (!wsa.Init()) {
    std::cerr << "Error: WSAStartup failed\n";
    return 1;
  }
#else
  std::signal(SIGPIPE, SIG_IGN);
#endif

  if (!opts.shm_name.empty()) {
#if defined(_WIN32)
    std::cerr << "Error: --shm-name is only supported on Linux\n";
    return 1;
#else
    if (opts.uds_path.empty()) {
      std::cerr << "Error: --shm-name requires --uds <path>\n";
      return 1;
    }
    if (opts.ping_only) {
      std::cerr << "Error: --shm-name cannot be combined with --ping-only\n";
      return 1;
    }
#endif
  }

  // Pre-serialize synthetic InferRequest body / raw frame once for read-only sharing.
  std::vector<uint8_t> raw_frame_bytes;
  std::vector<uint8_t> shared_req_body;
  if (!opts.ping_only) {
    const size_t nbytes = static_cast<size_t>(opts.width) *
                          static_cast<size_t>(opts.height) * 3U;
    raw_frame_bytes.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
      raw_frame_bytes[i] = static_cast<uint8_t>((i * 31U + 17U) & 0xFFU);
    }

    if (opts.shm_name.empty()) {
      edge_infer::InferRequest template_req;
      template_req.width = opts.width;
      template_req.height = opts.height;
      template_req.channels = 3;
      template_req.format = edge_infer::PixelFormat::kBgr888;
      template_req.owned_payload = raw_frame_bytes;
      shared_req_body = edge_infer::EncodeInferRequestBody(template_req);
    }
  }

  std::shared_ptr<edge_infer::ShmArena> shm_arena;
  if (!opts.shm_name.empty()) {
    shm_arena = std::make_shared<edge_infer::ShmArena>();
    if (!shm_arena->Attach(opts.shm_name)) {
      std::cerr << "Error: failed to attach POSIX SHM arena: " << opts.shm_name
                << "\n";
      return 1;
    }
    if (raw_frame_bytes.size() > shm_arena->slot_bytes()) {
      std::cerr << "Error: synthetic frame (" << raw_frame_bytes.size()
                << " bytes) exceeds SHM slot_bytes ("
                << shm_arena->slot_bytes() << " bytes)\n";
      return 1;
    }
  }

  std::atomic<uint32_t> global_seq{1};
  std::vector<ThreadMetrics> thread_metrics(opts.threads);
  std::vector<std::thread> workers;
  workers.reserve(opts.threads);

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  size_t ready_workers = 0;
  bool start_go = false;
  std::chrono::steady_clock::time_point bench_start{};
  std::chrono::steady_clock::time_point deadline{};

  for (size_t tid = 0; tid < opts.threads; ++tid) {
    workers.emplace_back([&, tid]() {
      ThreadMetrics& m = thread_metrics[tid];
      ClientSocket sock;

      bool ok_conn = false;
      if (!opts.uds_path.empty()) {
        ok_conn = sock.ConnectUds(opts.uds_path, m.connect_error);
      } else {
        ok_conn = sock.ConnectTcp(opts.host, opts.port, m.connect_error);
      }
      m.connected = ok_conn;

      // Signal main that connection attempt completed and wait for start gun.
      {
        std::unique_lock<std::mutex> lock(gate_mu);
        ++ready_workers;
        if (ready_workers == opts.threads) {
          gate_cv.notify_all();
        }
        gate_cv.wait(lock, [&] { return start_go; });
      }
      if (!ok_conn) {
        ++m.error_count;
        return;
      }

      if (opts.requests_per_thread > 0) {
        m.latencies_ms.reserve(
            static_cast<size_t>(std::min<uint64_t>(opts.requests_per_thread, 100000)));
      } else {
        m.latencies_ms.reserve(4096);
      }

      edge_infer::FrameDecoder decoder;
      std::deque<edge_infer::Frame> ready_frames;
      std::vector<edge_infer::Frame> decoded_batch;
      uint8_t recv_buf[kRecvChunkBytes];

      uint64_t iter = 0;
      for (;;) {
        if (opts.requests_per_thread > 0) {
          if (iter >= opts.requests_per_thread) {
            break;
          }
        } else {
          if (std::chrono::steady_clock::now() >= deadline) {
            break;
          }
        }
        ++iter;

        const uint32_t seq_id =
            global_seq.fetch_add(1, std::memory_order_relaxed);
        std::vector<uint8_t> wire_frame;
        uint32_t shm_slot_id = 0;
        const bool use_shm = (shm_arena != nullptr);
        std::chrono::steady_clock::time_point t0{};

        if (opts.ping_only) {
          wire_frame = edge_infer::EncodeFrame(edge_infer::MsgType::kPing,
                                               seq_id, nullptr, 0);
          t0 = std::chrono::steady_clock::now();
        } else if (use_shm) {
          bool acquired = false;
          const auto acquire_deadline =
              std::chrono::steady_clock::now() + std::chrono::seconds(5);
          while (std::chrono::steady_clock::now() < acquire_deadline) {
            if (shm_arena->AcquireSlot(&shm_slot_id)) {
              acquired = true;
              break;
            }
            if (opts.requests_per_thread == 0 &&
                std::chrono::steady_clock::now() >= deadline) {
              break;
            }
            std::this_thread::yield();
          }
          if (!acquired) {
            if (opts.requests_per_thread == 0 &&
                std::chrono::steady_clock::now() >= deadline) {
              break;
            }
            ++m.error_count;
            continue;
          }

          t0 = std::chrono::steady_clock::now();
          uint8_t* slot_ptr = shm_arena->SlotData(shm_slot_id);
          std::memcpy(slot_ptr, raw_frame_bytes.data(), raw_frame_bytes.size());

          edge_infer::ShmInferDescriptor desc;
          desc.slot_id = shm_slot_id;
          desc.width = opts.width;
          desc.height = opts.height;
          desc.channels = 3;
          desc.format = edge_infer::PixelFormat::kBgr888;
          desc.data_bytes = static_cast<uint32_t>(raw_frame_bytes.size());
          desc.generation = shm_arena->generation();

          const auto desc_body = edge_infer::EncodeShmInferRequestBody(desc);
          wire_frame = edge_infer::EncodeFrame(
              edge_infer::MsgType::kShmInferRequest, seq_id, desc_body);
        } else {
          wire_frame = edge_infer::EncodeFrame(
              edge_infer::MsgType::kInferRequest, seq_id, shared_req_body);
          t0 = std::chrono::steady_clock::now();
        }

        if (!sock.SendAll(wire_frame.data(), wire_frame.size())) {
          if (use_shm && shm_arena->IsSlotAllocated(shm_slot_id)) {
            shm_arena->ReleaseSlot(shm_slot_id);
          }
          ++m.error_count;
          break;
        }

        // Receive until one complete response frame is decoded.
        while (ready_frames.empty()) {
          const int64_t n = sock.RecvSome(recv_buf, sizeof(recv_buf));
          if (n <= 0) {
            break;
          }
          decoded_batch.clear();
          decoder.Feed(recv_buf, static_cast<size_t>(n), decoded_batch);
          for (auto& f : decoded_batch) {
            ready_frames.push_back(std::move(f));
          }
        }

        if (ready_frames.empty()) {
          if (use_shm && shm_arena->IsSlotAllocated(shm_slot_id)) {
            shm_arena->ReleaseSlot(shm_slot_id);
          }
          ++m.error_count;
          break;
        }

        edge_infer::Frame resp = std::move(ready_frames.front());
        ready_frames.pop_front();

        const auto t1 = std::chrono::steady_clock::now();
        const double lat_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (resp.seq_id != seq_id) {
          ++m.error_count;
          continue;
        }

        if (opts.ping_only) {
          if (resp.type == edge_infer::MsgType::kPong) {
            ++m.ok_count;
            m.latencies_ms.push_back(lat_ms);
          } else {
            ++m.error_count;
          }
        } else {
          if (resp.type != edge_infer::MsgType::kInferResponse) {
            ++m.error_count;
            continue;
          }
          edge_infer::InferResult res;
          if (!edge_infer::DecodeInferResponseBody(
                  resp.body.empty() ? nullptr : resp.body.data(),
                  resp.body.size(), &res)) {
            ++m.error_count;
            continue;
          }
          if (res.status == edge_infer::StatusCode::kOk) {
            ++m.ok_count;
            m.latencies_ms.push_back(lat_ms);
          } else if (res.status == edge_infer::StatusCode::kQueueFull) {
            ++m.queue_full_count;
          } else {
            ++m.error_count;
          }
        }
      }

      sock.Close();
    });
  }

  // Wait for all workers to finish connecting before starting the timer.
  {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&] { return ready_workers == opts.threads; });
    bench_start = std::chrono::steady_clock::now();
    deadline = bench_start + std::chrono::seconds(opts.duration_sec);
    start_go = true;
  }
  gate_cv.notify_all();

  for (auto& t : workers) {
    if (t.joinable()) {
      t.join();
    }
  }
  const auto bench_end = std::chrono::steady_clock::now();
  const double elapsed_sec =
      std::max(1e-6, std::chrono::duration<double>(bench_end - bench_start).count());

  uint64_t total_ok = 0;
  uint64_t total_queue_full = 0;
  uint64_t total_errors = 0;
  size_t connected_threads = 0;
  size_t total_samples = 0;

  for (const auto& m : thread_metrics) {
    if (m.connected) {
      ++connected_threads;
    } else if (!m.connect_error.empty()) {
      std::cerr << "[Worker connect error] " << m.connect_error << "\n";
    }
    total_ok += m.ok_count;
    total_queue_full += m.queue_full_count;
    total_errors += m.error_count;
    total_samples += m.latencies_ms.size();
  }

  std::vector<double> all_latencies;
  all_latencies.reserve(total_samples);
  for (const auto& m : thread_metrics) {
    all_latencies.insert(all_latencies.end(), m.latencies_ms.begin(),
                         m.latencies_ms.end());
  }
  std::sort(all_latencies.begin(), all_latencies.end());

  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;

  if (!all_latencies.empty()) {
    const double sum =
        std::accumulate(all_latencies.begin(), all_latencies.end(), 0.0);
    mean_ms = sum / static_cast<double>(all_latencies.size());
    p50_ms = ComputePercentile(all_latencies, 0.50);
    p95_ms = ComputePercentile(all_latencies, 0.95);
    p99_ms = ComputePercentile(all_latencies, 0.99);
    max_ms = all_latencies.back();
  }

  const uint64_t total_requests = total_ok + total_queue_full + total_errors;
  const double qps = static_cast<double>(total_requests) / elapsed_sec;
  const double ok_qps = static_cast<double>(total_ok) / elapsed_sec;

  std::string target;
  if (!opts.shm_name.empty()) {
    target = "shm://" + opts.shm_name + " via unix://" + opts.uds_path;
  } else if (!opts.uds_path.empty()) {
    target = "unix://" + opts.uds_path;
  } else {
    target = opts.host + ":" + std::to_string(opts.port);
  }
  const std::string mode =
      opts.ping_only ? "ping"
                     : ("infer " + std::to_string(opts.width) + "x" +
                        std::to_string(opts.height));

  std::cout << "\n+----------------------------------+------------------------+\n"
            << "| Edge Infer Benchmark Metric      | Value                  |\n"
            << "+----------------------------------+------------------------+\n"
            << "| Target                           | " << std::left
            << std::setw(22) << target << " |\n"
            << "| Mode                             | " << std::setw(22) << mode
            << " |\n"
            << "| Threads (connected/total)        | " << std::setw(22)
            << (std::to_string(connected_threads) + "/" +
                std::to_string(opts.threads))
            << " |\n"
            << "| Total Requests                   | " << std::setw(22)
            << total_requests << " |\n"
            << "| OK Responses                     | " << std::setw(22)
            << total_ok << " |\n"
            << "| Rejected / Backpressure          | " << std::setw(22)
            << total_queue_full << " |\n"
            << "| Errors                           | " << std::setw(22)
            << total_errors << " |\n"
            << std::fixed << std::setprecision(3)
            << "| Elapsed (s)                      | " << std::setw(22)
            << elapsed_sec << " |\n"
            << "| QPS (total)                      | " << std::setw(22) << qps
            << " |\n"
            << "| QPS (ok)                         | " << std::setw(22)
            << ok_qps << " |\n"
            << "| Latency Mean (ms)                | " << std::setw(22)
            << mean_ms << " |\n"
            << "| Latency p50  (ms)                | " << std::setw(22)
            << p50_ms << " |\n"
            << "| Latency p95  (ms)                | " << std::setw(22)
            << p95_ms << " |\n"
            << "| Latency p99  (ms)                | " << std::setw(22)
            << p99_ms << " |\n"
            << "| Latency Max  (ms)                | " << std::setw(22)
            << max_ms << " |\n"
            << "+----------------------------------+------------------------+\n";

  if (!opts.output_json.empty()) {
    std::ofstream ofs(opts.output_json);
    if (!ofs.is_open()) {
      std::cerr << "Error: failed to open JSON output path: "
                << opts.output_json << "\n";
      return 1;
    }
    ofs << std::fixed << std::setprecision(3)
        << "{\n"
        << "  \"target\": \"" << EscapeJsonString(target) << "\",\n"
        << "  \"mode\": \"" << EscapeJsonString(mode) << "\",\n"
        << "  \"threads\": " << opts.threads << ",\n"
        << "  \"connected_threads\": " << connected_threads << ",\n"
        << "  \"width\": " << opts.width << ",\n"
        << "  \"height\": " << opts.height << ",\n"
        << "  \"elapsed_sec\": " << elapsed_sec << ",\n"
        << "  \"total_requests\": " << total_requests << ",\n"
        << "  \"ok_count\": " << total_ok << ",\n"
        << "  \"queue_full_count\": " << total_queue_full << ",\n"
        << "  \"error_count\": " << total_errors << ",\n"
        << "  \"qps\": " << qps << ",\n"
        << "  \"ok_qps\": " << ok_qps << ",\n"
        << "  \"latency_ms\": {\n"
        << "    \"mean\": " << mean_ms << ",\n"
        << "    \"p50\": " << p50_ms << ",\n"
        << "    \"p95\": " << p95_ms << ",\n"
        << "    \"p99\": " << p99_ms << ",\n"
        << "    \"max\": " << max_ms << "\n"
        << "  }\n"
        << "}\n";
    ofs.close();
    std::cout << "Benchmark JSON report written to: " << opts.output_json
              << "\n";
  }

  return (connected_threads > 0 && (total_ok + total_queue_full) > 0) ? 0 : 1;
}
