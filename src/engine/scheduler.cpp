#include "edge_infer/scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

#include "edge_infer/logger.hpp"

namespace edge_infer {
namespace {

void LogMessage(LogLevel lvl, int line, const std::string& msg) {
  Logger::Instance().Log(lvl, __FILE__, line, msg);
}

}  // namespace

InferScheduler::InferScheduler(SchedulerConfig cfg)
    : cfg_(std::move(cfg)),
      buffer_pool_(BufferPool::Create(cfg_.buffer_pool_blocks,
                                      cfg_.buffer_block_bytes)),
      queue_(cfg_.queue_capacity, cfg_.policy) {
  if (cfg_.num_workers == 0) {
    cfg_.num_workers = 1;
  }
  if (cfg_.max_batch_size == 0) {
    cfg_.max_batch_size = 1;
  }
  latency_samples_.reserve(1024);
}

InferScheduler::~InferScheduler() { Shutdown(); }

StatusCode InferScheduler::Start() {
  if (stopping_.load(std::memory_order_acquire)) {
    return StatusCode::kShuttingDown;
  }
  if (started_.load(std::memory_order_acquire)) {
    return StatusCode::kOk;
  }

  std::vector<std::unique_ptr<IInferBackend>> backends;
  backends.reserve(cfg_.num_workers);

  auto cleanup_backends = [&backends]() {
    for (auto& b : backends) {
      if (b) {
        b->Release();
      }
    }
    backends.clear();
  };

  BackendConfig backend_cfg = cfg_.backend_cfg;
  backend_cfg.max_batch =
      std::max<int>(backend_cfg.max_batch, static_cast<int>(cfg_.max_batch_size));

  for (size_t i = 0; i < cfg_.num_workers; ++i) {
    auto backend = CreateBackend(backend_cfg.type);
    if (!backend) {
      std::ostringstream oss;
      oss << "Failed to create inference backend for worker " << i;
      LogMessage(LogLevel::kError, __LINE__, oss.str());
      cleanup_backends();
      return StatusCode::kNotSupported;
    }

    const StatusCode init_st = backend->Init(backend_cfg);
    if (init_st != StatusCode::kOk) {
      std::ostringstream oss;
      oss << "Worker " << i
          << " backend Init failed: " << StatusCodeToString(init_st);
      LogMessage(LogLevel::kError, __LINE__, oss.str());
      backend->Release();
      cleanup_backends();
      return init_st;
    }

    const StatusCode warmup_st = backend->Warmup(1);
    if (warmup_st != StatusCode::kOk) {
      std::ostringstream oss;
      oss << "Worker " << i
          << " backend Warmup failed: " << StatusCodeToString(warmup_st);
      LogMessage(LogLevel::kError, __LINE__, oss.str());
      backend->Release();
      cleanup_backends();
      return warmup_st;
    }

    backends.push_back(std::move(backend));
  }

  workers_.reserve(cfg_.num_workers);
  for (size_t i = 0; i < cfg_.num_workers; ++i) {
    workers_.emplace_back(&InferScheduler::WorkerLoop, this, i,
                          std::move(backends[i]));
  }

  started_.store(true, std::memory_order_release);
  {
    std::ostringstream oss;
    oss << "InferScheduler started with " << cfg_.num_workers
        << " workers, queue_capacity=" << queue_.capacity()
        << ", max_batch=" << cfg_.max_batch_size
        << ", max_batch_wait_us=" << cfg_.max_batch_wait_us;
    LogMessage(LogLevel::kInfo, __LINE__, oss.str());
  }
  return StatusCode::kOk;
}

StatusCode InferScheduler::SubmitAsync(InferRequest req,
                                       CompletionCallback cb) {
  if (stopping_.load(std::memory_order_acquire)) {
    const uint64_t early_seq = req.seq_id;
    req.pooled_payload.reset();
    req.owned_payload.clear();
    InferResult res;
    res.seq_id = early_seq;
    res.status = StatusCode::kShuttingDown;
    res.error_msg = "Scheduler is shutting down";
    if (cb) {
      cb(std::move(res));
    }
    return StatusCode::kShuttingDown;
  }

  if (!started_.load(std::memory_order_acquire)) {
    const uint64_t early_seq = req.seq_id;
    req.pooled_payload.reset();
    req.owned_payload.clear();
    InferResult res;
    res.seq_id = early_seq;
    res.status = StatusCode::kBackendError;
    res.error_msg = "Scheduler is not started";
    if (cb) {
      cb(std::move(res));
    }
    return StatusCode::kBackendError;
  }

  if (req.enqueue_time.time_since_epoch().count() == 0) {
    req.enqueue_time = std::chrono::steady_clock::now();
  }

  const uint64_t seq_id = req.seq_id;
  submitted_.fetch_add(1, std::memory_order_relaxed);
  pending_.fetch_add(1, std::memory_order_acq_rel);

  // Retain a copy of cb in case TryPush rejects/closes (since TryPush takes by value).
  CompletionCallback reject_cb = cb;
  TaskItem item{std::move(req), std::move(cb)};
  TaskItem dropped;
  const PushStatus ps = queue_.TryPush(std::move(item), &dropped);

  switch (ps) {
    case PushStatus::kPushed:
      reject_cb = nullptr;
      return StatusCode::kOk;

    case PushStatus::kDroppedOldestAndPushed: {
      reject_cb = nullptr;
      dropped_count_.fetch_add(1, std::memory_order_relaxed);
      pending_.fetch_sub(1, std::memory_order_acq_rel);

      const uint64_t dropped_seq = dropped.req.seq_id;
      dropped.req.pooled_payload.reset();
      dropped.req.owned_payload.clear();

      if (dropped.cb) {
        InferResult res;
        res.seq_id = dropped_seq;
        res.status = StatusCode::kQueueFull;
        res.error_msg = "dropped by backpressure";
        dropped.cb(std::move(res));
      }
      return StatusCode::kOk;
    }

    case PushStatus::kRejectedFull: {
      rejected_count_.fetch_add(1, std::memory_order_relaxed);
      pending_.fetch_sub(1, std::memory_order_acq_rel);
      if (reject_cb) {
        InferResult res;
        res.seq_id = seq_id;
        res.status = StatusCode::kQueueFull;
        res.error_msg = "queue full";
        reject_cb(std::move(res));
      }
      return StatusCode::kQueueFull;
    }

    case PushStatus::kClosed: {
      rejected_count_.fetch_add(1, std::memory_order_relaxed);
      pending_.fetch_sub(1, std::memory_order_acq_rel);
      if (reject_cb) {
        InferResult res;
        res.seq_id = seq_id;
        res.status = StatusCode::kShuttingDown;
        res.error_msg = "Scheduler is shutting down";
        reject_cb(std::move(res));
      }
      return StatusCode::kShuttingDown;
    }
  }

  return StatusCode::kBackendError;
}

InferResult InferScheduler::SubmitSync(InferRequest req) {
  auto promise = std::make_shared<std::promise<InferResult>>();
  auto future = promise->get_future();
  auto fulfilled = std::make_shared<std::atomic<bool>>(false);

  const uint64_t seq_id = req.seq_id;
  const StatusCode st =
      SubmitAsync(std::move(req), [promise, fulfilled](InferResult res) {
        bool expected = false;
        if (fulfilled->compare_exchange_strong(expected, true,
                                               std::memory_order_acq_rel)) {
          promise->set_value(std::move(res));
        }
      });

  if (st != StatusCode::kOk && !fulfilled->load(std::memory_order_acquire)) {
    bool expected = false;
    if (fulfilled->compare_exchange_strong(expected, true,
                                           std::memory_order_acq_rel)) {
      InferResult fallback;
      fallback.seq_id = seq_id;
      fallback.status = st;
      fallback.error_msg = StatusCodeToString(st);
      promise->set_value(std::move(fallback));
    }
  }

  return future.get();
}

void InferScheduler::Shutdown() {
  bool expected = false;
  if (!stopping_.compare_exchange_strong(expected, true,
                                         std::memory_order_acq_rel)) {
    return;
  }

  queue_.Shutdown();
  for (auto& w : workers_) {
    if (w.joinable()) {
      w.join();
    }
  }
  workers_.clear();
}

void InferScheduler::WorkerLoop(size_t worker_idx,
                                std::unique_ptr<IInferBackend> backend) {
#ifdef __linux__
  if (cfg_.pin_cpu_affinity) {
    int core = -1;
    if (!cfg_.cpu_cores.empty()) {
      core = cfg_.cpu_cores[worker_idx % cfg_.cpu_cores.size()];
    } else {
      const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
      if (ncpus > 0) {
        core = static_cast<int>(worker_idx % static_cast<size_t>(ncpus));
      }
    }
    if (core >= 0 && core < CPU_SETSIZE) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(core, &cpuset);
      const int rc = ::pthread_setaffinity_np(::pthread_self(),
                                              sizeof(cpu_set_t), &cpuset);
      if (rc != 0) {
        std::ostringstream oss;
        oss << "Worker " << worker_idx << " failed to pin to CPU core " << core
            << " (rc=" << rc << ")";
        LogMessage(LogLevel::kWarn, __LINE__, oss.str());
      } else {
        std::ostringstream oss;
        oss << "Worker " << worker_idx << " pinned to CPU core " << core;
        LogMessage(LogLevel::kDebug, __LINE__, oss.str());
      }
    }
  }
#else
  (void)worker_idx;
#endif

  const size_t max_batch = std::max<size_t>(1U, cfg_.max_batch_size);
  std::vector<TaskItem> batch;
  batch.reserve(max_batch);
  std::vector<const InferRequest*> req_ptrs;
  req_ptrs.reserve(max_batch);
  std::vector<InferResult> results;
  results.reserve(max_batch);

  for (;;) {
    batch.clear();
    const size_t n =
        queue_.PopBatch(max_batch, cfg_.max_batch_wait_us, batch);
    if (n == 0) {
      break;
    }

    results.clear();
    results.resize(n);

    if (!backend) {
      for (size_t i = 0; i < n; ++i) {
        results[i].seq_id = batch[i].req.seq_id;
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "Null inference backend";
      }
    } else if (n == 1U) {
      results[0].seq_id = batch[0].req.seq_id;
      const StatusCode st = backend->Infer(batch[0].req, results[0]);
      if (results[0].status == StatusCode::kOk && st != StatusCode::kOk) {
        results[0].status = st;
        if (results[0].error_msg.empty()) {
          results[0].error_msg = StatusCodeToString(st);
        }
      }
    } else {
      req_ptrs.clear();
      for (size_t i = 0; i < n; ++i) {
        req_ptrs.push_back(&batch[i].req);
      }
      const StatusCode st = backend->InferBatch(req_ptrs, results);
      if (results.size() != n) {
        results.resize(n);
      }
      bool any_item_failed = false;
      for (size_t i = 0; i < n; ++i) {
        if (results[i].status != StatusCode::kOk) {
          any_item_failed = true;
          break;
        }
      }
      if (st != StatusCode::kOk && !any_item_failed) {
        for (size_t i = 0; i < n; ++i) {
          results[i].status = st;
          if (results[i].error_msg.empty()) {
            results[i].error_msg = StatusCodeToString(st);
          }
        }
      }
    }

    total_batches_.fetch_add(1, std::memory_order_relaxed);
    const auto done_tp = std::chrono::steady_clock::now();

    // Release SHM slots and BufferPool blocks for the entire batch BEFORE
    // invoking any completion callback so resources are freed before clients
    // receive kInferResponse.
    for (size_t i = 0; i < n; ++i) {
      batch[i].req.pooled_payload.reset();
      batch[i].req.owned_payload.clear();
    }

    for (size_t i = 0; i < n; ++i) {
      TaskItem& task = batch[i];
      InferResult& res = results[i];
      res.seq_id = task.req.seq_id;

      const auto enqueue_tp =
          (task.req.enqueue_time.time_since_epoch().count() != 0)
              ? task.req.enqueue_time
              : done_tp;
      const double wall_ms =
          std::chrono::duration<double, std::milli>(done_tp - enqueue_tp)
              .count();
      res.total_ms = wall_ms;

      completed_.fetch_add(1, std::memory_order_relaxed);
      if (res.status == StatusCode::kOk) {
        ok_count_.fetch_add(1, std::memory_order_relaxed);
      } else {
        error_count_.fetch_add(1, std::memory_order_relaxed);
      }
      RecordLatency(wall_ms);

      pending_.fetch_sub(1, std::memory_order_acq_rel);

      if (task.cb) {
        task.cb(std::move(res));
      }
    }
  }

  if (backend) {
    backend->Release();
  }
}

void InferScheduler::RecordLatency(double total_ms) {
  std::lock_guard<std::mutex> lock(latency_mu_);
  if (latency_samples_.size() < kMaxLatencySamples) {
    latency_samples_.push_back(total_ms);
  } else {
    const size_t idx =
        static_cast<size_t>(completed_.load(std::memory_order_relaxed)) %
        kMaxLatencySamples;
    latency_samples_[idx] = total_ms;
  }
}

LatencyStats InferScheduler::GetStats() const {
  LatencyStats s;
  s.submitted = submitted_.load(std::memory_order_relaxed);
  s.completed = completed_.load(std::memory_order_relaxed);
  s.ok_count = ok_count_.load(std::memory_order_relaxed);
  s.rejected_count = rejected_count_.load(std::memory_order_relaxed);
  s.dropped_count = dropped_count_.load(std::memory_order_relaxed);
  s.error_count = error_count_.load(std::memory_order_relaxed);
  s.pending = pending_.load(std::memory_order_acquire);
  s.total_batches = total_batches_.load(std::memory_order_relaxed);
  s.avg_batch_size = (s.total_batches > 0)
                         ? (static_cast<double>(s.completed) /
                            static_cast<double>(s.total_batches))
                         : 0.0;

  std::vector<double> samples;
  {
    std::lock_guard<std::mutex> lock(latency_mu_);
    samples = latency_samples_;
  }

  if (!samples.empty()) {
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) {
      sum += v;
    }
    const size_t n = samples.size();
    auto percentile = [&samples, n](double p) -> double {
      const double pos = p * static_cast<double>(n - 1);
      const size_t lo = static_cast<size_t>(pos);
      const size_t hi = std::min(lo + 1, n - 1);
      const double frac = pos - static_cast<double>(lo);
      return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };

    s.mean_ms = sum / static_cast<double>(n);
    s.p50_ms = percentile(0.50);
    s.p95_ms = percentile(0.95);
    s.p99_ms = percentile(0.99);
    s.max_ms = samples.back();
  }

  return s;
}

}  // namespace edge_infer
