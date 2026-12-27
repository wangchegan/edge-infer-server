#pragma once

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "edge_infer/bounded_queue.hpp"
#include "edge_infer/buffer_pool.hpp"
#include "edge_infer/infer_backend.hpp"
#include "edge_infer/types.hpp"

namespace edge_infer {

struct SchedulerConfig {
  size_t num_workers = 2;
  size_t queue_capacity = 32;
  BackpressurePolicy policy = BackpressurePolicy::kRejectWhenFull;
  size_t buffer_pool_blocks = 32;
  size_t buffer_block_bytes = 640U * 640U * 3U;
  bool pin_cpu_affinity = false;
  std::vector<int> cpu_cores;
  size_t max_batch_size = 1;       // >1 enables dynamic batching in workers
  uint32_t max_batch_wait_us = 0;  // coalescing window when max_batch_size > 1
  BackendConfig backend_cfg;
};

class InferScheduler {
 public:
  using CompletionCallback = std::function<void(InferResult)>;

  explicit InferScheduler(SchedulerConfig cfg);
  ~InferScheduler();

  InferScheduler(const InferScheduler&) = delete;
  InferScheduler& operator=(const InferScheduler&) = delete;

  StatusCode Start();

  // Submits request asynchronously. If backpressure rejects the request,
  // callback is invoked synchronously (or returns kQueueFull) cleanly without leaks.
  StatusCode SubmitAsync(InferRequest req, CompletionCallback cb);

  // Blocking convenience wrapper over SubmitAsync.
  InferResult SubmitSync(InferRequest req);

  // Gracefully drains all in-flight tasks until pending == 0 and joins workers.
  void Shutdown();

  std::shared_ptr<BufferPool> buffer_pool() const { return buffer_pool_; }
  uint64_t pending_count() const {
    return pending_.load(std::memory_order_acquire);
  }
  LatencyStats GetStats() const;

 private:
  struct TaskItem {
    InferRequest req;
    CompletionCallback cb;
  };

  void WorkerLoop(size_t worker_idx, std::unique_ptr<IInferBackend> backend);
  void RecordLatency(double total_ms);

  SchedulerConfig cfg_;
  std::shared_ptr<BufferPool> buffer_pool_;
  BoundedQueue<TaskItem> queue_;
  std::vector<std::thread> workers_;

  std::atomic<bool> started_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<uint64_t> submitted_{0};
  std::atomic<uint64_t> completed_{0};
  std::atomic<uint64_t> ok_count_{0};
  std::atomic<uint64_t> rejected_count_{0};
  std::atomic<uint64_t> dropped_count_{0};
  std::atomic<uint64_t> error_count_{0};
  std::atomic<uint64_t> pending_{0};
  std::atomic<uint64_t> total_batches_{0};

  mutable std::mutex latency_mu_;
  std::vector<double> latency_samples_;
  static constexpr size_t kMaxLatencySamples = 65536;
};

}  // namespace edge_infer
