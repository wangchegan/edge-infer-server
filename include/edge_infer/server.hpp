#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "edge_infer/scheduler.hpp"

namespace edge_infer {

struct ServerConfig {
  std::string tcp_host = "0.0.0.0";
  uint16_t tcp_port = 9090;  // 0 disables TCP or lets OS pick ephemeral if enable_tcp=true
  bool enable_tcp = true;
  std::string uds_path = "/tmp/edge_infer.sock";
  bool enable_uds = true;    // Linux AF_UNIX; ignored on Windows
  std::string shm_name;      // Non-empty (e.g. "/edge_infer_shm") enables POSIX SHM zero-copy on Linux
  size_t shm_slots = 32;
  size_t shm_slot_bytes = 2U * 1024U * 1024U;
  size_t max_connections = 256;
  int idle_timeout_sec = 60;
};

class IpcNetServer {
 public:
  virtual ~IpcNetServer() = default;

  virtual StatusCode Init() = 0;
  // Blocks in event loop until RequestStop() is called.
  virtual void Run() = 0;
  // Async-signal-safe stop trigger (uses eventfd on Linux).
  virtual void RequestStop() = 0;
  virtual uint16_t bound_tcp_port() const = 0;
  virtual size_t active_connections() const = 0;
};

std::unique_ptr<IpcNetServer> CreatePlatformServer(const ServerConfig& cfg,
                                                   InferScheduler& scheduler);

}  // namespace edge_infer
