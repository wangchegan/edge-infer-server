#if defined(__linux__) || defined(__unix__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <signal.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "edge_infer/infer_backend.hpp"
#include "edge_infer/logger.hpp"
#include "edge_infer/scheduler.hpp"
#include "edge_infer/server.hpp"
#include "edge_infer/shm_pool.hpp"

namespace {

std::atomic<edge_infer::IpcNetServer*> g_active_server{nullptr};
std::atomic<bool> g_stop_signal_received{false};
std::atomic<int> g_in_signal_handler{0};

void HandleSignal(int /*signum*/) {
  const int saved_errno = errno;
  g_in_signal_handler.fetch_add(1, std::memory_order_seq_cst);
  g_stop_signal_received.store(true, std::memory_order_release);
  edge_infer::IpcNetServer* srv =
      g_active_server.load(std::memory_order_seq_cst);
  if (srv != nullptr) {
    srv->RequestStop();
  }
  g_in_signal_handler.fetch_sub(1, std::memory_order_seq_cst);
  errno = saved_errno;
}

#if defined(__linux__) || defined(__unix__)
void BlockStopSignals() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  (void)::pthread_sigmask(SIG_BLOCK, &set, nullptr);
}

void UnblockStopSignals() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGINT);
  sigaddset(&set, SIGTERM);
  (void)::pthread_sigmask(SIG_UNBLOCK, &set, nullptr);
}
#endif

void InstallSignalHandlers() {
#if defined(__linux__) || defined(__unix__)
  struct sigaction sa{};
  sa.sa_handler = HandleSignal;
  sigemptyset(&sa.sa_mask);
  sigaddset(&sa.sa_mask, SIGINT);
  sigaddset(&sa.sa_mask, SIGTERM);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);

  struct sigaction ign{};
  ign.sa_handler = SIG_IGN;
  sigemptyset(&ign.sa_mask);
  ign.sa_flags = 0;
  ::sigaction(SIGPIPE, &ign, nullptr);
#else
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);
#endif
}

void RestoreSignalHandlers() {
#if defined(__linux__) || defined(__unix__)
  struct sigaction sa{};
  sa.sa_handler = SIG_DFL;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);
#else
  std::signal(SIGINT, SIG_DFL);
  std::signal(SIGTERM, SIG_DFL);
#endif
}

// Guarantees no concurrent/re-entrant HandleSignal invocation can observe or
// dereference the IpcNetServer pointer once teardown begins.
void DetachActiveServer() {
#if defined(__linux__) || defined(__unix__)
  BlockStopSignals();
#endif
  RestoreSignalHandlers();
  g_active_server.exchange(nullptr, std::memory_order_seq_cst);
  while (g_in_signal_handler.load(std::memory_order_seq_cst) != 0) {
    std::this_thread::yield();
  }
}

struct CliOptions {
  std::string backend = "mock";
  std::string model_path;
  std::string engine_cache_path;
  std::string calib_dir;
  std::string calib_cache_path;
  std::string precision = "fp16";
  std::string tcp_host = "0.0.0.0";
  uint16_t tcp_port = 9090;
  bool enable_tcp = true;
  std::string uds_path = "/tmp/edge_infer.sock";
  bool enable_uds = true;
  std::string shm_name;
  size_t shm_slots = 32;
  size_t shm_slot_bytes = 2U * 1024U * 1024U;
  size_t workers = 2;
  size_t queue_cap = 32;
  size_t max_batch = 1;
  uint32_t batch_wait_us = 0;
  std::string policy = "reject";
  int input_w = 640;
  int input_h = 640;
  int num_classes = 80;
  int num_keypoints = 0;
  float conf = 0.25f;
  float nms = 0.45f;
  int threads = 4;
  int device_id = 0;
  bool use_gpu = true;
  bool use_cuda_postprocess = true;
  std::vector<std::string> fp16_layers;
  int mock_us = 1000;
  std::vector<int> pin_cores;
  int idle_timeout_sec = 60;
  size_t max_conn = 256;
  std::string log_level = "info";
  bool show_help = false;
};

void PrintUsage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n\n"
      << "Backend options:\n"
      << "  --backend <mock|ort|trt>      Inference backend (default: mock)\n"
      << "  --model <path>                Model path (.onnx or .engine)\n"
      << "  --engine-cache <path>         TensorRT serialized engine cache path\n"
      << "  --calib-dir <path>            Calibration image dir for INT8 PTQ\n"
      << "  --calib-cache <path>          TensorRT INT8 calibration cache path\n"
      << "  --precision <fp32|fp16|int8>  Execution precision (default: fp16)\n"
      << "  --input-w <W>                 Model input width (default: 640)\n"
      << "  --input-h <H>                 Model input height (default: 640)\n"
      << "  --num-classes <N>             YOLOv8 class count (default: 80)\n"
      << "  --num-keypoints <N>           YOLOv8 pose keypoint count, 0=det "
         "(default: 0)\n"
      << "  --conf <float>                Confidence threshold [0,1] (default: "
         "0.25)\n"
      << "  --nms <float>                 NMS IoU threshold [0,1] (default: "
         "0.45)\n"
      << "  --threads <N>                 ORT intra-op threads (default: 4)\n"
      << "  --device-id <N>               GPU device ID (default: 0)\n"
      << "  --cpu                         Disable GPU execution (CPU only)\n"
      << "  --fp16-layers <csv>           Comma-separated TRT layer patterns forced to FP16 in INT8 mode\n"
      << "  --cpu-postproc                Disable fused CUDA YOLOv8 postprocess (use CPU decode)\n"
      << "  --mock-us <us>                Mock inference latency us (default: "
         "1000)\n\n"
      << "Network / IPC options:\n"
      << "  --tcp-host <ip>               TCP bind IP (default: 0.0.0.0)\n"
      << "  --tcp-port <port>             TCP bind port (default: 9090)\n"
      << "  --no-tcp                      Disable TCP listener\n"
      << "  --uds <path>                  Unix Domain Socket path (default: "
         "/tmp/edge_infer.sock)\n"
      << "  --no-uds                      Disable Unix Domain Socket listener\n"
      << "  --shm-name <name>             Enable POSIX SHM zero-copy arena on Linux (default: disabled)\n"
      << "  --shm-slots <N>               POSIX SHM arena slot count (default: 32)\n"
      << "  --shm-slot-bytes <bytes>      Bytes per POSIX SHM slot (default: 2097152)\n"
      << "  --max-conn <N>                Max concurrent connections (default: "
         "256)\n"
      << "  --idle-timeout <sec>          Idle connection timeout sec (default: "
         "60)\n\n"
      << "Scheduler options:\n"
      << "  --workers <N>                 Worker thread count (default: 2)\n"
      << "  --queue-cap <N>               Bounded queue capacity (default: 32)\n"
      << "  --max-batch <N>               Dynamic batch max size (default: 1)\n"
      << "  --batch-wait-us <us>          Dynamic batch coalescing window us (default: 0)\n"
      << "  --policy <reject|drop_oldest> Backpressure policy (default: reject)\n"
      << "  --pin-cores <0,1,2,3>         Pin workers to comma-separated CPU "
         "cores\n\n"
      << "General options:\n"
      << "  --log-level <debug|info|warn|error>  Log verbosity (default: info)\n"
      << "  --help                               Show this help message\n";
}

bool ParseInt(const std::string& s, int& out) {
  if (s.empty()) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  long val = std::strtol(s.c_str(), &end, 10);
  if (errno == ERANGE || end == s.c_str() || *end != '\0' || val < INT_MIN ||
      val > INT_MAX) {
    return false;
  }
  out = static_cast<int>(val);
  return true;
}

bool ParseFloat(const std::string& s, float& out) {
  if (s.empty()) {
    return false;
  }
  errno = 0;
  char* end = nullptr;
  const float val = std::strtof(s.c_str(), &end);
  if (errno == ERANGE || end == s.c_str() || *end != '\0' ||
      !std::isfinite(val)) {
    return false;
  }
  out = val;
  return true;
}

bool ParseCoreList(const std::string& spec, std::vector<int>& out) {
  out.clear();
  if (spec.empty()) {
    return false;
  }
  std::stringstream ss(spec);
  std::string token;
  while (std::getline(ss, token, ',')) {
    int core = -1;
    if (!ParseInt(token, core) || core < 0) {
      return false;
    }
    out.push_back(core);
  }
  return !out.empty();
}

bool ParseCsvPatterns(const std::string& spec, std::vector<std::string>& out) {
  out.clear();
  if (spec.empty()) {
    return false;
  }
  std::stringstream ss(spec);
  std::string token;
  while (std::getline(ss, token, ',')) {
    if (!token.empty()) {
      out.push_back(token);
    }
  }
  return !out.empty();
}

bool ParseLogLevel(const std::string& s, edge_infer::LogLevel& out) {
  if (s == "debug") {
    out = edge_infer::LogLevel::kDebug;
    return true;
  }
  if (s == "info") {
    out = edge_infer::LogLevel::kInfo;
    return true;
  }
  if (s == "warn" || s == "warning") {
    out = edge_infer::LogLevel::kWarn;
    return true;
  }
  if (s == "error") {
    out = edge_infer::LogLevel::kError;
    return true;
  }
  return false;
}

bool ParseArgs(int argc, char** argv, CliOptions& opts, std::string& err_msg) {
  auto require_value = [&](int& idx, const std::string& flag,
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
    } else if (arg == "--backend") {
      if (!require_value(i, arg, val)) return false;
      if (val != "mock" && val != "ort" && val != "trt") {
        err_msg = "Invalid --backend value: " + val + " (expected mock|ort|trt)";
        return false;
      }
      opts.backend = val;
    } else if (arg == "--model") {
      if (!require_value(i, arg, opts.model_path)) return false;
    } else if (arg == "--engine-cache") {
      if (!require_value(i, arg, opts.engine_cache_path)) return false;
    } else if (arg == "--calib-dir") {
      if (!require_value(i, arg, opts.calib_dir)) return false;
    } else if (arg == "--calib-cache") {
      if (!require_value(i, arg, opts.calib_cache_path)) return false;
    } else if (arg == "--precision") {
      if (!require_value(i, arg, val)) return false;
      if (val != "fp32" && val != "fp16" && val != "int8") {
        err_msg =
            "Invalid --precision value: " + val + " (expected fp32|fp16|int8)";
        return false;
      }
      opts.precision = val;
    } else if (arg == "--tcp-host") {
      if (!require_value(i, arg, opts.tcp_host)) return false;
    } else if (arg == "--tcp-port") {
      if (!require_value(i, arg, val)) return false;
      int port = -1;
      if (!ParseInt(val, port) || port < 0 || port > 65535) {
        err_msg = "Invalid --tcp-port value: " + val;
        return false;
      }
      opts.tcp_port = static_cast<uint16_t>(port);
    } else if (arg == "--no-tcp") {
      opts.enable_tcp = false;
    } else if (arg == "--uds") {
      if (!require_value(i, arg, opts.uds_path)) return false;
    } else if (arg == "--no-uds") {
      opts.enable_uds = false;
    } else if (arg == "--shm-name") {
      if (!require_value(i, arg, opts.shm_name)) return false;
    } else if (arg == "--shm-slots") {
      if (!require_value(i, arg, val)) return false;
      int slots = 0;
      if (!ParseInt(val, slots) || slots < 1 ||
          slots > static_cast<int>(edge_infer::kShmMaxSlots)) {
        err_msg = "Invalid --shm-slots value: " + val;
        return false;
      }
      opts.shm_slots = static_cast<size_t>(slots);
    } else if (arg == "--shm-slot-bytes") {
      if (!require_value(i, arg, val)) return false;
      int bytes = 0;
      if (!ParseInt(val, bytes) || bytes < 64) {
        err_msg = "Invalid --shm-slot-bytes value: " + val;
        return false;
      }
      opts.shm_slot_bytes = static_cast<size_t>(bytes);
    } else if (arg == "--workers") {
      if (!require_value(i, arg, val)) return false;
      int w = 0;
      if (!ParseInt(val, w) || w <= 0) {
        err_msg = "Invalid --workers value: " + val;
        return false;
      }
      opts.workers = static_cast<size_t>(w);
    } else if (arg == "--queue-cap") {
      if (!require_value(i, arg, val)) return false;
      int q = 0;
      if (!ParseInt(val, q) || q <= 0) {
        err_msg = "Invalid --queue-cap value: " + val;
        return false;
      }
      opts.queue_cap = static_cast<size_t>(q);
    } else if (arg == "--max-batch") {
      if (!require_value(i, arg, val)) return false;
      int mb = 0;
      if (!ParseInt(val, mb) || mb <= 0) {
        err_msg = "Invalid --max-batch value: " + val;
        return false;
      }
      opts.max_batch = static_cast<size_t>(mb);
    } else if (arg == "--batch-wait-us") {
      if (!require_value(i, arg, val)) return false;
      int bw = -1;
      if (!ParseInt(val, bw) || bw < 0) {
        err_msg = "Invalid --batch-wait-us value: " + val;
        return false;
      }
      opts.batch_wait_us = static_cast<uint32_t>(bw);
    } else if (arg == "--policy") {
      if (!require_value(i, arg, val)) return false;
      if (val != "reject" && val != "drop_oldest") {
        err_msg = "Invalid --policy value: " + val +
                  " (expected reject|drop_oldest)";
        return false;
      }
      opts.policy = val;
    } else if (arg == "--input-w") {
      if (!require_value(i, arg, val)) return false;
      int w = 0;
      if (!ParseInt(val, w) || w <= 0) {
        err_msg = "Invalid --input-w value: " + val;
        return false;
      }
      opts.input_w = w;
    } else if (arg == "--input-h") {
      if (!require_value(i, arg, val)) return false;
      int h = 0;
      if (!ParseInt(val, h) || h <= 0) {
        err_msg = "Invalid --input-h value: " + val;
        return false;
      }
      opts.input_h = h;
    } else if (arg == "--num-classes") {
      if (!require_value(i, arg, val)) return false;
      int nc = 0;
      if (!ParseInt(val, nc) || nc <= 0) {
        err_msg = "Invalid --num-classes value: " + val;
        return false;
      }
      opts.num_classes = nc;
    } else if (arg == "--num-keypoints") {
      if (!require_value(i, arg, val)) return false;
      int nk = -1;
      if (!ParseInt(val, nk) || nk < 0) {
        err_msg = "Invalid --num-keypoints value: " + val;
        return false;
      }
      opts.num_keypoints = nk;
    } else if (arg == "--conf") {
      if (!require_value(i, arg, val)) return false;
      float conf = 0.0f;
      if (!ParseFloat(val, conf) || conf < 0.0f || conf > 1.0f) {
        err_msg = "Invalid --conf value: " + val + " (expected [0, 1])";
        return false;
      }
      opts.conf = conf;
    } else if (arg == "--nms") {
      if (!require_value(i, arg, val)) return false;
      float nms = 0.0f;
      if (!ParseFloat(val, nms) || nms < 0.0f || nms > 1.0f) {
        err_msg = "Invalid --nms value: " + val + " (expected [0, 1])";
        return false;
      }
      opts.nms = nms;
    } else if (arg == "--threads") {
      if (!require_value(i, arg, val)) return false;
      int th = 0;
      if (!ParseInt(val, th) || th <= 0) {
        err_msg = "Invalid --threads value: " + val;
        return false;
      }
      opts.threads = th;
    } else if (arg == "--device-id") {
      if (!require_value(i, arg, val)) return false;
      int dev = -1;
      if (!ParseInt(val, dev) || dev < 0) {
        err_msg = "Invalid --device-id value: " + val;
        return false;
      }
      opts.device_id = dev;
    } else if (arg == "--cpu") {
      opts.use_gpu = false;
    } else if (arg == "--fp16-layers") {
      if (!require_value(i, arg, val)) return false;
      if (!ParseCsvPatterns(val, opts.fp16_layers)) {
        err_msg = "Invalid --fp16-layers list: " + val;
        return false;
      }
    } else if (arg == "--cpu-postproc") {
      opts.use_cuda_postprocess = false;
    } else if (arg == "--mock-us") {
      if (!require_value(i, arg, val)) return false;
      int us = -1;
      if (!ParseInt(val, us) || us < 0) {
        err_msg = "Invalid --mock-us value: " + val;
        return false;
      }
      opts.mock_us = us;
    } else if (arg == "--pin-cores") {
      if (!require_value(i, arg, val)) return false;
      if (!ParseCoreList(val, opts.pin_cores)) {
        err_msg = "Invalid --pin-cores list: " + val;
        return false;
      }
    } else if (arg == "--idle-timeout") {
      if (!require_value(i, arg, val)) return false;
      int sec = -1;
      if (!ParseInt(val, sec) || sec < 0) {
        err_msg = "Invalid --idle-timeout value: " + val;
        return false;
      }
      opts.idle_timeout_sec = sec;
    } else if (arg == "--max-conn") {
      if (!require_value(i, arg, val)) return false;
      int mc = 0;
      if (!ParseInt(val, mc) || mc <= 0) {
        err_msg = "Invalid --max-conn value: " + val;
        return false;
      }
      opts.max_conn = static_cast<size_t>(mc);
    } else if (arg == "--log-level") {
      if (!require_value(i, arg, val)) return false;
      edge_infer::LogLevel lvl = edge_infer::LogLevel::kInfo;
      if (!ParseLogLevel(val, lvl)) {
        err_msg = "Invalid --log-level value: " + val +
                  " (expected debug|info|warn|error)";
        return false;
      }
      opts.log_level = val;
    } else {
      err_msg = "Unknown option: " + arg;
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opts;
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

  edge_infer::LogLevel log_lvl = edge_infer::LogLevel::kInfo;
  ParseLogLevel(opts.log_level, log_lvl);
  edge_infer::Logger::Instance().SetLevel(log_lvl);

#if defined(__linux__) || defined(__unix__)
  // Mask SIGINT/SIGTERM before spawning scheduler worker threads so all child
  // threads inherit the blocked mask and signals only deliver to main().
  BlockStopSignals();
#endif
  InstallSignalHandlers();

  edge_infer::SchedulerConfig sched_cfg;
  sched_cfg.num_workers = opts.workers;
  sched_cfg.queue_capacity = opts.queue_cap;
  sched_cfg.policy = (opts.policy == "drop_oldest")
                         ? edge_infer::BackpressurePolicy::kDropOldest
                         : edge_infer::BackpressurePolicy::kRejectWhenFull;
  sched_cfg.buffer_pool_blocks = std::max<size_t>(
      32, opts.queue_cap + opts.workers * std::max<size_t>(2, opts.max_batch));
  sched_cfg.buffer_block_bytes =
      static_cast<size_t>(opts.input_w) * static_cast<size_t>(opts.input_h) * 3U;
  sched_cfg.pin_cpu_affinity = !opts.pin_cores.empty();
  sched_cfg.cpu_cores = opts.pin_cores;
  sched_cfg.max_batch_size = opts.max_batch;
  sched_cfg.max_batch_wait_us = opts.batch_wait_us;

  sched_cfg.backend_cfg.type = edge_infer::ParseBackendType(opts.backend);
  sched_cfg.backend_cfg.model_path = opts.model_path;
  sched_cfg.backend_cfg.engine_cache_path = opts.engine_cache_path;
  sched_cfg.backend_cfg.calib_dir = opts.calib_dir;
  sched_cfg.backend_cfg.calib_cache_path = opts.calib_cache_path;
  sched_cfg.backend_cfg.precision =
      edge_infer::ParsePrecisionMode(opts.precision);
  sched_cfg.backend_cfg.input_w = opts.input_w;
  sched_cfg.backend_cfg.input_h = opts.input_h;
  sched_cfg.backend_cfg.max_batch = static_cast<int>(opts.max_batch);
  sched_cfg.backend_cfg.intra_threads = opts.threads;
  sched_cfg.backend_cfg.device_id = opts.device_id;
  sched_cfg.backend_cfg.use_gpu = opts.use_gpu;
  sched_cfg.backend_cfg.fp16_fallback_patterns = opts.fp16_layers;
  sched_cfg.backend_cfg.use_cuda_postprocess = opts.use_cuda_postprocess;
  sched_cfg.backend_cfg.mock_latency_us = opts.mock_us;
  sched_cfg.backend_cfg.post_cfg.num_classes = opts.num_classes;
  sched_cfg.backend_cfg.post_cfg.num_keypoints = opts.num_keypoints;
  sched_cfg.backend_cfg.post_cfg.conf_threshold = opts.conf;
  sched_cfg.backend_cfg.post_cfg.nms_threshold = opts.nms;

  edge_infer::InferScheduler scheduler(sched_cfg);
  const edge_infer::StatusCode start_rc = scheduler.Start();
  if (start_rc != edge_infer::StatusCode::kOk) {
    EI_LOG_ERROR("Failed to start InferScheduler: "
                 << edge_infer::StatusCodeToString(start_rc));
    RestoreSignalHandlers();
    return 1;
  }

  edge_infer::ServerConfig srv_cfg;
  srv_cfg.tcp_host = opts.tcp_host;
  srv_cfg.tcp_port = opts.tcp_port;
  srv_cfg.enable_tcp = opts.enable_tcp;
  srv_cfg.uds_path = opts.uds_path;
  srv_cfg.enable_uds = opts.enable_uds;
  srv_cfg.shm_name = opts.shm_name;
  srv_cfg.shm_slots = opts.shm_slots;
  srv_cfg.shm_slot_bytes = opts.shm_slot_bytes;
  srv_cfg.max_connections = opts.max_conn;
  srv_cfg.idle_timeout_sec = opts.idle_timeout_sec;

  auto server = edge_infer::CreatePlatformServer(srv_cfg, scheduler);
  const edge_infer::StatusCode init_rc = server->Init();
  if (init_rc != edge_infer::StatusCode::kOk) {
    EI_LOG_ERROR("Failed to initialize network server: "
                 << edge_infer::StatusCodeToString(init_rc));
    RestoreSignalHandlers();
    scheduler.Shutdown();
    return 1;
  }

  g_active_server.store(server.get(), std::memory_order_seq_cst);
#if defined(__linux__) || defined(__unix__)
  // Unmask SIGINT/SIGTERM exclusively on the main thread right before Run().
  UnblockStopSignals();
#endif
  if (g_stop_signal_received.load(std::memory_order_acquire)) {
    server->RequestStop();
  }

  EI_LOG_INFO("edge_infer_server ready (backend="
              << opts.backend << ", precision=" << opts.precision
              << ", workers=" << opts.workers
              << ", queue_cap=" << opts.queue_cap
              << ", policy=" << opts.policy
              << ", max_batch=" << opts.max_batch
              << ", batch_wait_us=" << opts.batch_wait_us
              << ", shm="
              << (opts.shm_name.empty() ? std::string("disabled")
                                        : opts.shm_name)
              << ")");

  server->Run();

  // Atomically detach server pointer, restore SIG_DFL, and wait for any
  // active signal handler before shutting down scheduler / destroying server.
  DetachActiveServer();

  EI_LOG_INFO("Shutting down InferScheduler and draining in-flight tasks...");
  scheduler.Shutdown();
  server.reset();

  const edge_infer::LatencyStats stats = scheduler.GetStats();
  std::cout << "\n================ Edge Infer Server Shutdown Summary "
               "================\n"
            << std::fixed << std::setprecision(3)
            << "  submitted : " << stats.submitted << "\n"
            << "  ok        : " << stats.ok_count << "\n"
            << "  rejected  : " << stats.rejected_count << "\n"
            << "  dropped   : " << stats.dropped_count << "\n"
            << "  errors    : " << stats.error_count << "\n"
            << "  pending   : " << stats.pending << "\n"
            << "  batches   : " << stats.total_batches << "\n"
            << "  avg_batch : " << stats.avg_batch_size << "\n"
            << "  mean (ms) : " << stats.mean_ms << "\n"
            << "  p50  (ms) : " << stats.p50_ms << "\n"
            << "  p95  (ms) : " << stats.p95_ms << "\n"
            << "  p99  (ms) : " << stats.p99_ms << "\n"
            << "  max  (ms) : " << stats.max_ms << "\n";

  if (auto pool = scheduler.buffer_pool()) {
    const auto pstats = pool->GetStats();
    std::cout << "  pool hits : " << pstats.pool_hits
              << " (fallback allocs: " << pstats.fallback_allocs
              << ", in_use: " << pstats.in_use << ")\n";
  }
  std::cout
      << "====================================================================="
         "=\n";

  return 0;
}
