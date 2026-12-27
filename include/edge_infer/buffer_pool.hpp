#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "edge_infer/types.hpp"

namespace edge_infer {

struct BufferPoolStats {
  size_t total_blocks = 0;
  size_t block_capacity = 0;
  size_t in_use = 0;
  uint64_t pool_hits = 0;
  uint64_t fallback_allocs = 0;
};

// Thread-safe fixed-block buffer pool with RAII auto-return and optional
// custom allocator/deallocator (e.g., cudaMallocHost / cudaFreeHost).
class BufferPool : public std::enable_shared_from_this<BufferPool> {
 public:
  using AllocFn = std::function<uint8_t*(size_t)>;
  using FreeFn = std::function<void(uint8_t*)>;

  static std::shared_ptr<BufferPool> Create(size_t num_blocks,
                                            size_t block_capacity,
                                            bool pinned = false,
                                            AllocFn alloc_fn = nullptr,
                                            FreeFn free_fn = nullptr) {
    return std::shared_ptr<BufferPool>(new BufferPool(
        num_blocks, block_capacity, pinned, std::move(alloc_fn),
        std::move(free_fn)));
  }

  ~BufferPool() {
    std::lock_guard<std::mutex> lock(mu_);
    for (uint8_t* ptr : all_blocks_) {
      free_fn_(ptr);
    }
    all_blocks_.clear();
    free_list_.clear();
  }

  BufferPool(const BufferPool&) = delete;
  BufferPool& operator=(const BufferPool&) = delete;

  // Acquires a buffer of at least `required_bytes`.
  // Falls back to heap allocation if the pool is exhausted or request exceeds
  // block_capacity, while keeping ownership safe via shared_ptr deleter.
  PooledBufferPtr Acquire(size_t required_bytes) {
    uint8_t* raw = nullptr;
    size_t cap = block_capacity_;
    bool is_pooled = false;

    if (required_bytes <= block_capacity_) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!free_list_.empty()) {
        raw = free_list_.back();
        free_list_.pop_back();
        is_pooled = true;
        ++pool_hits_;
        ++in_use_;
      }
    }

    if (is_pooled) {
      std::weak_ptr<BufferPool> weak_self = shared_from_this();
      auto* block = new BufferBlock{raw, cap, required_bytes, pinned_};
      return PooledBufferPtr(block, [weak_self](BufferBlock* b) {
        if (!b) return;
        if (auto self = weak_self.lock()) {
          self->ReleasePooled(b->data);
        }
        // If pool already destroyed (shouldn't happen in normal lifecycle),
        // pool destructor already freed all_blocks_.
        delete b;
      });
    }

    // Fallback heap allocation
    ++fallback_allocs_;
    size_t alloc_size = required_bytes == 0 ? 1 : required_bytes;
    auto* heap_mem = new uint8_t[alloc_size];
    auto* block = new BufferBlock{heap_mem, alloc_size, required_bytes, false};
    return PooledBufferPtr(block, [](BufferBlock* b) {
      if (!b) return;
      delete[] b->data;
      delete b;
    });
  }

  BufferPoolStats GetStats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return BufferPoolStats{
        all_blocks_.size(),
        block_capacity_,
        in_use_,
        pool_hits_.load(std::memory_order_relaxed),
        fallback_allocs_.load(std::memory_order_relaxed),
    };
  }

 private:
  BufferPool(size_t num_blocks, size_t block_capacity, bool pinned,
             AllocFn alloc_fn, FreeFn free_fn)
      : block_capacity_(block_capacity == 0 ? 1 : block_capacity),
        pinned_(pinned),
        alloc_fn_(alloc_fn ? std::move(alloc_fn)
                           : [](size_t n) { return new uint8_t[n]; }),
        free_fn_(free_fn ? std::move(free_fn)
                         : [](uint8_t* p) { delete[] p; }) {
    all_blocks_.reserve(num_blocks);
    free_list_.reserve(num_blocks);
    for (size_t i = 0; i < num_blocks; ++i) {
      uint8_t* ptr = alloc_fn_(block_capacity_);
      if (ptr != nullptr) {
        all_blocks_.push_back(ptr);
        free_list_.push_back(ptr);
      }
    }
  }

  void ReleasePooled(uint8_t* ptr) {
    std::lock_guard<std::mutex> lock(mu_);
    free_list_.push_back(ptr);
    if (in_use_ > 0) {
      --in_use_;
    }
  }

  size_t block_capacity_;
  bool pinned_;
  AllocFn alloc_fn_;
  FreeFn free_fn_;

  mutable std::mutex mu_;
  std::vector<uint8_t*> all_blocks_;
  std::vector<uint8_t*> free_list_;
  size_t in_use_ = 0;
  std::atomic<uint64_t> pool_hits_{0};
  std::atomic<uint64_t> fallback_allocs_{0};
};

}  // namespace edge_infer
