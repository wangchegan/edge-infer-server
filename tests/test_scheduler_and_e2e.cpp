#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#ifdef __linux__
#include <sys/un.h>
#endif
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "edge_infer/protocol.hpp"
#include "edge_infer/scheduler.hpp"
#include "edge_infer/server.hpp"
#include "edge_infer/shm_pool.hpp"
#include "test_framework.hpp"

namespace {

using namespace edge_infer;

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidSock = INVALID_SOCKET;

struct WinsockInitGuard {
  WinsockInitGuard() {
    WSADATA wsa{};
    WSAStartup(MAKEWORD(2, 2), &wsa);
  }
  ~WinsockInitGuard() { WSACleanup(); }
};

void EnsureSocketsReady() {
  static WinsockInitGuard guard;
  (void)guard;
}

void CloseSocket(NativeSocket s) {
  if (s != kInvalidSock) {
    ::closesocket(s);
  }
}

void SetSocketTimeoutMs(NativeSocket s, int timeout_ms) {
  const DWORD tv = static_cast<DWORD>(timeout_ms);
  ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv),
               static_cast<int>(sizeof(tv)));
  ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv),
               static_cast<int>(sizeof(tv)));
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidSock = -1;

void EnsureSocketsReady() {}

void CloseSocket(NativeSocket s) {
  if (s != kInvalidSock) {
    ::close(s);
  }
}

void SetSocketTimeoutMs(NativeSocket s, int timeout_ms) {
  struct timeval tv {};
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
#endif

class ScopedSocket {
 public:
  explicit ScopedSocket(NativeSocket fd = kInvalidSock) : fd_(fd) {}
  ~ScopedSocket() { Reset(); }

  ScopedSocket(const ScopedSocket&) = delete;
  ScopedSocket& operator=(const ScopedSocket&) = delete;

  ScopedSocket(ScopedSocket&& other) noexcept : fd_(other.fd_) {
    other.fd_ = kInvalidSock;
  }

  void Reset(NativeSocket fd = kInvalidSock) {
    if (fd_ != kInvalidSock) {
      CloseSocket(fd_);
    }
    fd_ = fd;
  }

  NativeSocket get() const { return fd_; }
  bool valid() const { return fd_ != kInvalidSock; }

 private:
  NativeSocket fd_;
};

ScopedSocket ConnectLoopback(uint16_t port) {
  EnsureSocketsReady();
  for (int attempt = 0; attempt < 50; ++attempt) {
    ScopedSocket sock(::socket(AF_INET, SOCK_STREAM, 0));
    if (!sock.valid()) {
      return ScopedSocket{};
    }
    SetSocketTimeoutMs(sock.get(), 5000);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

#if defined(_WIN32)
    const int rc = ::connect(sock.get(), reinterpret_cast<const sockaddr*>(&addr),
                             static_cast<int>(sizeof(addr)));
#else
    const int rc = ::connect(sock.get(), reinterpret_cast<const sockaddr*>(&addr),
                             static_cast<socklen_t>(sizeof(addr)));
#endif
    if (rc == 0) {
      return sock;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return ScopedSocket{};
}

#ifdef __linux__
ScopedSocket ConnectUds(const std::string& path) {
  for (int attempt = 0; attempt < 50; ++attempt) {
    ScopedSocket sock(::socket(AF_UNIX, SOCK_STREAM, 0));
    if (!sock.valid()) {
      return ScopedSocket{};
    }
    SetSocketTimeoutMs(sock.get(), 5000);

    sockaddr_un addr{};
    if (path.empty() || path.size() >= sizeof(addr.sun_path)) {
      return ScopedSocket{};
    }
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);

    const int rc = ::connect(sock.get(), reinterpret_cast<const sockaddr*>(&addr),
                             static_cast<socklen_t>(sizeof(addr)));
    if (rc == 0) {
      return sock;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return ScopedSocket{};
}
#endif

bool SendAll(NativeSocket sock, const uint8_t* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
#if defined(_WIN32)
    const int n = ::send(sock, reinterpret_cast<const char*>(data + sent),
                         static_cast<int>(len - sent), 0);
    if (n <= 0) {
      return false;
    }
#else
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    const ssize_t n = ::send(sock, data + sent, len - sent, flags);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
#endif
    sent += static_cast<size_t>(n);
  }
  return true;
}

bool RecvNextFrame(NativeSocket sock, FrameDecoder& decoder,
                   std::deque<Frame>& ready, Frame* out) {
  if (!ready.empty()) {
    *out = std::move(ready.front());
    ready.pop_front();
    return true;
  }

  uint8_t buf[4096];
  while (ready.empty()) {
#if defined(_WIN32)
    const int n = ::recv(sock, reinterpret_cast<char*>(buf),
                         static_cast<int>(sizeof(buf)), 0);
    if (n <= 0) {
      return false;
    }
#else
    const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
#endif
    std::vector<Frame> decoded;
    decoder.Feed(buf, static_cast<size_t>(n), decoded);
    for (auto& f : decoded) {
      ready.push_back(std::move(f));
    }
  }

  *out = std::move(ready.front());
  ready.pop_front();
  return true;
}

InferRequest MakeTestInferRequest(uint32_t seq_id, int32_t w = 64,
                                  int32_t h = 48) {
  InferRequest req;
  req.seq_id = seq_id;
  req.width = w;
  req.height = h;
  req.channels = 3;
  req.format = PixelFormat::kBgr888;
  req.owned_payload.assign(
      static_cast<size_t>(w) * static_cast<size_t>(h) * 3U,
      static_cast<uint8_t>((seq_id * 13U) & 0xFFU));
  return req;
}

}  // namespace

TEST(SchedulerTest, AsyncMultiThreadSubmissionAndStats) {
  SchedulerConfig cfg;
  cfg.num_workers = 4U;
  cfg.queue_capacity = 256U;
  cfg.policy = BackpressurePolicy::kRejectWhenFull;
  cfg.buffer_pool_blocks = 32U;
  cfg.buffer_block_bytes = 64U * 64U * 3U;
  cfg.backend_cfg.type = BackendType::kMock;
  cfg.backend_cfg.mock_latency_us = 200;
  cfg.backend_cfg.mock_inject_error = false;

  InferScheduler scheduler(cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  constexpr int kThreads = 4;
  constexpr int kReqsPerThread = 50;
  constexpr int kTotalReqs = kThreads * kReqsPerThread;

  std::atomic<int> completed_ok{0};
  std::atomic<int> submit_failures{0};

  std::vector<std::thread> submitters;
  submitters.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    submitters.emplace_back([&, t]() {
      for (int i = 0; i < kReqsPerThread; ++i) {
        const uint64_t seq =
            static_cast<uint64_t>(t * kReqsPerThread + i + 1);
        InferRequest req;
        req.seq_id = seq;
        req.width = 32;
        req.height = 32;
        req.channels = 3;
        req.format = PixelFormat::kBgr888;
        req.pooled_payload = scheduler.buffer_pool()->Acquire(32U * 32U * 3U);
        std::memset(req.pooled_payload->data, static_cast<int>(seq & 0xFFU),
                    req.pooled_payload->size);

        const StatusCode st = scheduler.SubmitAsync(
            std::move(req), [&, seq](InferResult res) {
              if (res.status == StatusCode::kOk && res.seq_id == seq) {
                completed_ok.fetch_add(1, std::memory_order_relaxed);
              }
            });
        if (st != StatusCode::kOk) {
          submit_failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& th : submitters) {
    th.join();
  }

  scheduler.Shutdown();

  EXPECT_EQ(submit_failures.load(), 0);
  EXPECT_EQ(completed_ok.load(), kTotalReqs);
  EXPECT_EQ(scheduler.pending_count(), 0U);
  EXPECT_EQ(scheduler.buffer_pool()->GetStats().in_use, 0U);

  const LatencyStats stats = scheduler.GetStats();
  EXPECT_EQ(stats.completed, static_cast<uint64_t>(kTotalReqs));
  EXPECT_EQ(stats.ok_count, static_cast<uint64_t>(kTotalReqs));
  EXPECT_EQ(stats.error_count, 0U);
  EXPECT_EQ(stats.pending, 0U);
  EXPECT_LE(stats.p50_ms, stats.p95_ms);
  EXPECT_LE(stats.p95_ms, stats.p99_ms);
  EXPECT_LE(stats.p99_ms, stats.max_ms);
  EXPECT_GT(stats.max_ms, 0.0);
}

TEST(SchedulerTest, BackpressureRejectionCleanWithoutLeaksOrHangs) {
  SchedulerConfig cfg;
  cfg.num_workers = 1U;
  cfg.queue_capacity = 2U;
  cfg.policy = BackpressurePolicy::kRejectWhenFull;
  cfg.buffer_pool_blocks = 8U;
  cfg.buffer_block_bytes = 32U * 32U * 3U;
  cfg.backend_cfg.type = BackendType::kMock;
  cfg.backend_cfg.mock_latency_us = 25000;  // 25 ms slow worker
  cfg.backend_cfg.mock_inject_error = false;

  InferScheduler scheduler(cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  std::atomic<int> sync_rejected{0};
  std::atomic<int> cb_ok{0};
  std::atomic<int> cb_rejected{0};

  for (uint32_t i = 1U; i <= 20U; ++i) {
    InferRequest req = MakeTestInferRequest(i, 16, 16);
    const StatusCode st =
        scheduler.SubmitAsync(std::move(req), [&](InferResult res) {
          if (res.status == StatusCode::kOk) {
            cb_ok.fetch_add(1, std::memory_order_relaxed);
          } else if (res.status == StatusCode::kQueueFull) {
            cb_rejected.fetch_add(1, std::memory_order_relaxed);
          }
        });
    if (st == StatusCode::kQueueFull) {
      sync_rejected.fetch_add(1, std::memory_order_relaxed);
    }
  }

  scheduler.Shutdown();

  const LatencyStats stats = scheduler.GetStats();
  EXPECT_EQ(scheduler.pending_count(), 0U);
  EXPECT_EQ(stats.pending, 0U);
  EXPECT_GT(stats.rejected_count, 0U);
  EXPECT_TRUE(sync_rejected.load() > 0 || cb_rejected.load() > 0);
  EXPECT_GT(cb_ok.load(), 0);
  EXPECT_EQ(scheduler.buffer_pool()->GetStats().in_use, 0U);
}

TEST(SchedulerTest, ErrorInjectionPropagatesBackendError) {
  SchedulerConfig cfg;
  cfg.num_workers = 2U;
  cfg.queue_capacity = 16U;
  cfg.backend_cfg.type = BackendType::kMock;
  cfg.backend_cfg.mock_latency_us = 100;
  cfg.backend_cfg.mock_inject_error = true;

  InferScheduler scheduler(cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  const InferResult sync_res = scheduler.SubmitSync(MakeTestInferRequest(1U, 16, 16));
  EXPECT_EQ(sync_res.seq_id, 1U);
  EXPECT_EQ(sync_res.status, StatusCode::kBackendError);

  std::atomic<bool> async_got_error{false};
  ASSERT_EQ(scheduler.SubmitAsync(MakeTestInferRequest(2U, 16, 16),
                                  [&](InferResult res) {
                                    if (res.seq_id == 2U &&
                                        res.status == StatusCode::kBackendError) {
                                      async_got_error.store(
                                          true, std::memory_order_relaxed);
                                    }
                                  }),
            StatusCode::kOk);

  scheduler.Shutdown();

  EXPECT_TRUE(async_got_error.load());
  EXPECT_EQ(scheduler.pending_count(), 0U);
  const LatencyStats stats = scheduler.GetStats();
  EXPECT_GE(stats.error_count, 2U);
  EXPECT_EQ(stats.ok_count, 0U);
}

TEST(EndToEndTest, TcpLoopbackPingFragmentedInferAndConcurrentClients) {
  SchedulerConfig sched_cfg;
  sched_cfg.num_workers = 4U;
  sched_cfg.queue_capacity = 64U;
  sched_cfg.policy = BackpressurePolicy::kRejectWhenFull;
  sched_cfg.buffer_pool_blocks = 32U;
  sched_cfg.buffer_block_bytes = 64U * 64U * 3U;
  sched_cfg.backend_cfg.type = BackendType::kMock;
  sched_cfg.backend_cfg.mock_latency_us = 300;
  sched_cfg.backend_cfg.mock_inject_error = false;

  InferScheduler scheduler(sched_cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  ServerConfig srv_cfg;
  srv_cfg.tcp_host = "127.0.0.1";
  srv_cfg.tcp_port = 0U;  // Ephemeral port
  srv_cfg.enable_tcp = true;
  srv_cfg.enable_uds = false;
  srv_cfg.max_connections = 64U;

  auto server = CreatePlatformServer(srv_cfg, scheduler);
  ASSERT_TRUE(server != nullptr);
  ASSERT_EQ(server->Init(), StatusCode::kOk);

  const uint16_t port = server->bound_tcp_port();
  ASSERT_GT(port, static_cast<uint16_t>(0));

  std::thread server_thread([&]() { server->Run(); });

  struct ServerGuard {
    IpcNetServer* srv;
    std::thread* th;
    InferScheduler* sched;
    bool stopped = false;

    void Stop() {
      if (!stopped) {
        stopped = true;
        if (srv != nullptr) {
          srv->RequestStop();
        }
        if (th != nullptr && th->joinable()) {
          th->join();
        }
        if (sched != nullptr) {
          sched->Shutdown();
        }
      }
    }
    ~ServerGuard() { Stop(); }
  } guard{server.get(), &server_thread, &scheduler};

  // 1. Single client: Ping -> Pong, then fragmented 2-chunk InferRequest -> InferResponse
  {
    ScopedSocket sock = ConnectLoopback(port);
    ASSERT_TRUE(sock.valid());

    FrameDecoder decoder;
    std::deque<Frame> ready;

    // Ping / Pong
    const auto ping_wire = EncodeFrame(MsgType::kPing, 1U, {'h', 'i'});
    ASSERT_TRUE(SendAll(sock.get(), ping_wire.data(), ping_wire.size()));

    Frame pong;
    ASSERT_TRUE(RecvNextFrame(sock.get(), decoder, ready, &pong));
    EXPECT_EQ(pong.type, MsgType::kPong);
    EXPECT_EQ(pong.seq_id, 1U);

    // Fragmented InferRequest sent in 2 chunks across a delay
    const InferRequest req = MakeTestInferRequest(2U, 64, 48);
    const auto req_body = EncodeInferRequestBody(req);
    const auto req_wire = EncodeFrame(MsgType::kInferRequest, 2U, req_body);
    const size_t split = req_wire.size() / 2U;

    ASSERT_TRUE(SendAll(sock.get(), req_wire.data(), split));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(
        SendAll(sock.get(), req_wire.data() + split, req_wire.size() - split));

    Frame resp_frame;
    ASSERT_TRUE(RecvNextFrame(sock.get(), decoder, ready, &resp_frame));
    EXPECT_EQ(resp_frame.type, MsgType::kInferResponse);
    EXPECT_EQ(resp_frame.seq_id, 2U);

    InferResult res;
    ASSERT_TRUE(DecodeInferResponseBody(resp_frame.body.data(),
                                        resp_frame.body.size(), &res));
    EXPECT_EQ(res.seq_id, 2U);
    EXPECT_EQ(res.status, StatusCode::kOk);
    ASSERT_FALSE(res.detections.empty());
    EXPECT_GT(res.detections[0].x2, res.detections[0].x1);
    EXPECT_GT(res.detections[0].y2, res.detections[0].y1);
    EXPECT_GT(res.detections[0].score, 0.0f);
  }

  // 2. 20 concurrent requests across 4 client threads (5 requests per thread)
  {
    constexpr int kClients = 4;
    constexpr int kReqsPerClient = 5;
    std::atomic<int> total_ok{0};

    std::vector<std::thread> clients;
    clients.reserve(kClients);
    for (int c = 0; c < kClients; ++c) {
      clients.emplace_back([&, c]() {
        ScopedSocket sock = ConnectLoopback(port);
        ASSERT_TRUE(sock.valid());

        FrameDecoder decoder;
        std::deque<Frame> ready;

        for (int i = 0; i < kReqsPerClient; ++i) {
          const uint32_t seq = static_cast<uint32_t>(100 + c * 10 + i);
          const auto body = EncodeInferRequestBody(MakeTestInferRequest(seq, 32, 32));
          const auto wire = EncodeFrame(MsgType::kInferRequest, seq, body);
          ASSERT_TRUE(SendAll(sock.get(), wire.data(), wire.size()));

          Frame f;
          ASSERT_TRUE(RecvNextFrame(sock.get(), decoder, ready, &f));
          ASSERT_EQ(f.type, MsgType::kInferResponse);
          ASSERT_EQ(f.seq_id, seq);

          InferResult res;
          ASSERT_TRUE(
              DecodeInferResponseBody(f.body.data(), f.body.size(), &res));
          if (res.status == StatusCode::kOk && res.seq_id == seq &&
              !res.detections.empty()) {
            total_ok.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }

    for (auto& th : clients) {
      th.join();
    }
    EXPECT_EQ(total_ok.load(), kClients * kReqsPerClient);
  }

  // 3. Clean graceful stop & drain verification
  guard.Stop();
  EXPECT_EQ(scheduler.pending_count(), 0U);
  EXPECT_EQ(scheduler.buffer_pool()->GetStats().in_use, 0U);
}

TEST(SchedulerTest, DynamicBatchingCoalescesRequests) {
  SchedulerConfig cfg;
  cfg.num_workers = 1U;
  cfg.queue_capacity = 64U;
  cfg.policy = BackpressurePolicy::kRejectWhenFull;
  cfg.buffer_pool_blocks = 32U;
  cfg.buffer_block_bytes = 32U * 32U * 3U;
  cfg.max_batch_size = 4U;
  cfg.max_batch_wait_us = 5000U;
  cfg.backend_cfg.type = BackendType::kMock;
  cfg.backend_cfg.mock_latency_us = 2000;
  cfg.backend_cfg.mock_inject_error = false;

  InferScheduler scheduler(cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  constexpr int kThreads = 4;
  constexpr int kReqsPerThread = 4;
  constexpr int kTotalReqs = kThreads * kReqsPerThread;

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  int ready_threads = 0;
  bool go = false;

  std::atomic<int> ok_callbacks{0};
  std::atomic<int> submit_errors{0};
  std::vector<std::thread> submitters;
  submitters.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    submitters.emplace_back([&, t]() {
      {
        std::unique_lock<std::mutex> lock(gate_mu);
        ++ready_threads;
        if (ready_threads == kThreads) {
          gate_cv.notify_all();
        }
        gate_cv.wait(lock, [&] { return go; });
      }
      for (int i = 0; i < kReqsPerThread; ++i) {
        const uint32_t seq = static_cast<uint32_t>(t * kReqsPerThread + i + 1);
        InferRequest req = MakeTestInferRequest(seq, 32, 32);
        const StatusCode st = scheduler.SubmitAsync(
            std::move(req), [&, seq](InferResult res) {
              if (res.status == StatusCode::kOk && res.seq_id == seq &&
                  !res.detections.empty()) {
                ok_callbacks.fetch_add(1, std::memory_order_relaxed);
              }
            });
        if (st != StatusCode::kOk) {
          submit_errors.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  {
    std::unique_lock<std::mutex> lock(gate_mu);
    gate_cv.wait(lock, [&] { return ready_threads == kThreads; });
    go = true;
  }
  gate_cv.notify_all();

  for (auto& th : submitters) {
    th.join();
  }

  scheduler.Shutdown();

  EXPECT_EQ(submit_errors.load(), 0);
  EXPECT_EQ(ok_callbacks.load(), kTotalReqs);
  EXPECT_EQ(scheduler.pending_count(), 0U);
  EXPECT_EQ(scheduler.buffer_pool()->GetStats().in_use, 0U);

  const LatencyStats stats = scheduler.GetStats();
  EXPECT_EQ(stats.ok_count, static_cast<uint64_t>(kTotalReqs));
  EXPECT_EQ(stats.completed, static_cast<uint64_t>(kTotalReqs));
  EXPECT_EQ(stats.pending, 0U);
  EXPECT_GT(stats.total_batches, 0U);
  EXPECT_LT(stats.total_batches, static_cast<uint64_t>(kTotalReqs));
  EXPECT_GT(stats.avg_batch_size, 1.0);
}

#ifdef __linux__
TEST(EndToEndTest, UdsPosixShmZeroCopyInferAndSlotCleanup) {
  const std::string suffix = std::to_string(static_cast<long long>(::getpid()));
  const std::string uds_path = "/tmp/edge_infer_test_shm_" + suffix + ".sock";
  const std::string shm_name = "/edge_infer_test_shm_" + suffix;

  SchedulerConfig sched_cfg;
  sched_cfg.num_workers = 2U;
  sched_cfg.queue_capacity = 32U;
  sched_cfg.policy = BackpressurePolicy::kRejectWhenFull;
  sched_cfg.buffer_pool_blocks = 16U;
  sched_cfg.buffer_block_bytes = 64U * 64U * 3U;
  sched_cfg.max_batch_size = 2U;
  sched_cfg.max_batch_wait_us = 1000U;
  sched_cfg.backend_cfg.type = BackendType::kMock;
  sched_cfg.backend_cfg.mock_latency_us = 200;
  sched_cfg.backend_cfg.mock_inject_error = false;

  InferScheduler scheduler(sched_cfg);
  ASSERT_EQ(scheduler.Start(), StatusCode::kOk);

  ServerConfig srv_cfg;
  srv_cfg.enable_tcp = false;
  srv_cfg.enable_uds = true;
  srv_cfg.uds_path = uds_path;
  srv_cfg.shm_name = shm_name;
  srv_cfg.shm_slots = 8U;
  srv_cfg.shm_slot_bytes = 64U * 64U * 3U;
  srv_cfg.max_connections = 32U;

  auto server = CreatePlatformServer(srv_cfg, scheduler);
  ASSERT_TRUE(server != nullptr);
  ASSERT_EQ(server->Init(), StatusCode::kOk);

  std::thread server_thread([&]() { server->Run(); });

  struct ShmServerGuard {
    std::unique_ptr<IpcNetServer>* srv;
    std::thread* th;
    InferScheduler* sched;
    bool stopped = false;

    void Stop() {
      if (!stopped) {
        stopped = true;
        if (srv != nullptr && *srv != nullptr) {
          (*srv)->RequestStop();
        }
        if (th != nullptr && th->joinable()) {
          th->join();
        }
        if (sched != nullptr) {
          sched->Shutdown();
        }
        if (srv != nullptr) {
          srv->reset();
        }
      }
    }
    ~ShmServerGuard() { Stop(); }
  } guard{&server, &server_thread, &scheduler};

  auto client_shm = std::make_shared<ShmArena>();
  ASSERT_TRUE(client_shm->Attach(shm_name));
  ASSERT_TRUE(client_shm->valid());
  EXPECT_EQ(client_shm->num_slots(), 8U);
  EXPECT_EQ(client_shm->slot_bytes(), 64U * 64U * 3U);
  EXPECT_NE(client_shm->generation(), 0ULL);

  // Send 8 zero-copy SHM inference requests across 2 concurrent UDS clients.
  constexpr int kClients = 2;
  constexpr int kReqsPerClient = 4;
  constexpr int32_t kImgW = 32;
  constexpr int32_t kImgH = 32;
  constexpr uint32_t kFrameBytes =
      static_cast<uint32_t>(kImgW * kImgH * 3);

  std::atomic<int> ok_count{0};
  std::vector<std::thread> clients;
  clients.reserve(kClients);

  for (int c = 0; c < kClients; ++c) {
    clients.emplace_back([&, c]() {
      ScopedSocket sock = ConnectUds(uds_path);
      ASSERT_TRUE(sock.valid());

      FrameDecoder decoder;
      std::deque<Frame> ready;

      for (int i = 0; i < kReqsPerClient; ++i) {
        const uint32_t seq = static_cast<uint32_t>(200 + c * 10 + i);
        uint32_t slot_id = 0;
        bool acquired = false;
        for (int tries = 0; tries < 200; ++tries) {
          if (client_shm->AcquireSlot(&slot_id)) {
            acquired = true;
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_TRUE(acquired);

        uint8_t* slot_ptr = client_shm->SlotData(slot_id);
        ASSERT_TRUE(slot_ptr != nullptr);
        std::memset(slot_ptr, static_cast<int>((seq * 17U) & 0xFFU),
                    kFrameBytes);

        ShmInferDescriptor desc;
        desc.slot_id = slot_id;
        desc.width = kImgW;
        desc.height = kImgH;
        desc.channels = 3;
        desc.format = PixelFormat::kBgr888;
        desc.data_bytes = kFrameBytes;
        desc.generation = client_shm->generation();

        const auto body = EncodeShmInferRequestBody(desc);
        const auto wire = EncodeFrame(MsgType::kShmInferRequest, seq, body);
        ASSERT_EQ(wire.size(), 45U);
        ASSERT_TRUE(SendAll(sock.get(), wire.data(), wire.size()));

        Frame resp;
        ASSERT_TRUE(RecvNextFrame(sock.get(), decoder, ready, &resp));
        ASSERT_EQ(resp.type, MsgType::kInferResponse);
        ASSERT_EQ(resp.seq_id, seq);

        InferResult res;
        ASSERT_TRUE(
            DecodeInferResponseBody(resp.body.data(), resp.body.size(), &res));
        EXPECT_EQ(res.seq_id, seq);
        EXPECT_EQ(res.status, StatusCode::kOk);
        ASSERT_FALSE(res.detections.empty());
        EXPECT_GT(res.detections[0].x2, res.detections[0].x1);
        EXPECT_GT(res.detections[0].y2, res.detections[0].y1);
        EXPECT_GT(res.detections[0].score, 0.0f);
        ok_count.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  for (auto& th : clients) {
    th.join();
  }
  EXPECT_EQ(ok_count.load(), kClients * kReqsPerClient);

  // Verify all SHM slots have been released back to FREE by the server.
  for (uint32_t s = 0; s < client_shm->num_slots(); ++s) {
    EXPECT_FALSE(client_shm->IsSlotAllocated(s));
  }

  // Verify validation failure (mismatched data_bytes) also releases the slot.
  {
    ScopedSocket sock = ConnectUds(uds_path);
    ASSERT_TRUE(sock.valid());
    uint32_t bad_slot = 0;
    ASSERT_TRUE(client_shm->AcquireSlot(&bad_slot));

    ShmInferDescriptor bad_desc;
    bad_desc.slot_id = bad_slot;
    bad_desc.width = kImgW;
    bad_desc.height = kImgH;
    bad_desc.channels = 3;
    bad_desc.format = PixelFormat::kBgr888;
    bad_desc.data_bytes = 123U;  // Does not match 32*32*3
    bad_desc.generation = client_shm->generation();

    const auto wire = EncodeFrame(MsgType::kShmInferRequest, 999U,
                                  EncodeShmInferRequestBody(bad_desc));
    ASSERT_TRUE(SendAll(sock.get(), wire.data(), wire.size()));

    FrameDecoder decoder;
    std::deque<Frame> ready;
    Frame resp;
    ASSERT_TRUE(RecvNextFrame(sock.get(), decoder, ready, &resp));
    EXPECT_EQ(resp.type, MsgType::kInferResponse);
    EXPECT_EQ(resp.seq_id, 999U);

    InferResult res;
    ASSERT_TRUE(
        DecodeInferResponseBody(resp.body.data(), resp.body.size(), &res));
    EXPECT_EQ(res.status, StatusCode::kInvalidArg);
    EXPECT_FALSE(client_shm->IsSlotAllocated(bad_slot));
  }

  client_shm->Close();
  client_shm.reset();

  // Clean server shutdown & POSIX shm_unlink verification.
  guard.Stop();
  EXPECT_EQ(scheduler.pending_count(), 0U);
  EXPECT_EQ(scheduler.buffer_pool()->GetStats().in_use, 0U);

  ShmArena probe;
  EXPECT_FALSE(probe.Attach(shm_name));
}
#endif  // __linux__
