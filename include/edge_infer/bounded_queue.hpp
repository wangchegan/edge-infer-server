#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <utility>
#include <vector>

namespace edge_infer {

enum class BackpressurePolicy : uint8_t {
  kRejectWhenFull = 0,
  kDropOldest = 1,
};

enum class PushStatus : uint8_t {
  kPushed = 0,
  kDroppedOldestAndPushed = 1,
  kRejectedFull = 2,
  kClosed = 3,
};

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t capacity,
                        BackpressurePolicy policy = BackpressurePolicy::kRejectWhenFull)
      : capacity_(capacity == 0 ? 1 : capacity), policy_(policy) {}

  PushStatus TryPush(T item, T* dropped_out = nullptr) {
    std::unique_lock<std::mutex> lock(mu_);
    if (closed_) {
      return PushStatus::kClosed;
    }
    if (queue_.size() >= capacity_) {
      if (policy_ == BackpressurePolicy::kRejectWhenFull) {
        ++rejected_count_;
        return PushStatus::kRejectedFull;
      }
      if (dropped_out != nullptr) {
        *dropped_out = std::move(queue_.front());
      }
      queue_.pop_front();
      ++dropped_count_;
      queue_.push_back(std::move(item));
      not_empty_.notify_one();
      return PushStatus::kDroppedOldestAndPushed;
    }
    queue_.push_back(std::move(item));
    not_empty_.notify_one();
    return PushStatus::kPushed;
  }

  bool WaitPop(T& out) {
    std::unique_lock<std::mutex> lock(mu_);
    not_empty_.wait(lock, [this] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
      return false;
    }
    out = std::move(queue_.front());
    queue_.pop_front();
    return true;
  }

  // Dynamic batching pop: blocks until at least 1 item is available (or closed),
  // then coalesces up to `max_batch` items within `max_wait_us` microseconds.
  // Returns 0 only when the queue is closed and empty.
  size_t PopBatch(size_t max_batch, uint32_t max_wait_us, std::vector<T>& out) {
    out.clear();
    const size_t limit = (max_batch == 0) ? 1 : max_batch;
    std::unique_lock<std::mutex> lock(mu_);
    not_empty_.wait(lock, [this] { return closed_ || !queue_.empty(); });
    if (queue_.empty()) {
      return 0;
    }

    auto drain_ready = [&]() {
      while (out.size() < limit && !queue_.empty()) {
        out.push_back(std::move(queue_.front()));
        queue_.pop_front();
      }
    };

    drain_ready();
    if (limit > 1 && max_wait_us > 0 && out.size() < limit && !closed_) {
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::microseconds(max_wait_us);
      while (out.size() < limit && !closed_) {
        if (!queue_.empty()) {
          drain_ready();
          continue;
        }
#if defined(__SANITIZE_THREAD__)
        // GCC 11 libtsan intercepts pthread_cond_timedwait (system_clock) but
        // not pthread_cond_clockwait (steady_clock), causing false mutex-lock
        // tracking. Keep monotonic deadline accounting while waiting via
        // system_clock under TSan so race detection remains 100% active.
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
          drain_ready();
          break;
        }
        const auto rem = std::chrono::duration_cast<
            std::chrono::system_clock::duration>(deadline - now);
        if (not_empty_.wait_until(lock, std::chrono::system_clock::now() + rem) ==
            std::cv_status::timeout) {
          drain_ready();
          if (std::chrono::steady_clock::now() >= deadline) {
            break;
          }
          continue;
        }
#else
        if (not_empty_.wait_until(lock, deadline) == std::cv_status::timeout) {
          drain_ready();
          break;
        }
#endif
        drain_ready();
      }
    }
    return out.size();
  }

  void Shutdown() {
    std::lock_guard<std::mutex> lock(mu_);
    closed_ = true;
    not_empty_.notify_all();
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return queue_.size();
  }

  size_t capacity() const { return capacity_; }
  bool is_closed() const {
    std::lock_guard<std::mutex> lock(mu_);
    return closed_;
  }
  uint64_t rejected_count() const {
    return rejected_count_.load(std::memory_order_relaxed);
  }
  uint64_t dropped_count() const {
    return dropped_count_.load(std::memory_order_relaxed);
  }

 private:
  size_t capacity_;
  BackpressurePolicy policy_;
  mutable std::mutex mu_;
  std::condition_variable not_empty_;
  std::deque<T> queue_;
  bool closed_ = false;
  std::atomic<uint64_t> rejected_count_{0};
  std::atomic<uint64_t> dropped_count_{0};
};

}  // namespace edge_infer
