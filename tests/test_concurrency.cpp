#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "edge_infer/bounded_queue.hpp"
#include "edge_infer/buffer_pool.hpp"
#include "test_framework.hpp"

namespace {

using namespace edge_infer;

}  // namespace

TEST(BufferPoolTest, PreallocatedHitsRaiiReturnAndFallbacks) {
  auto pool = BufferPool::Create(4U, 1024U);
  ASSERT_TRUE(pool != nullptr);

  {
    std::vector<PooledBufferPtr> held;
    for (size_t i = 0; i < 4U; ++i) {
      auto blk = pool->Acquire(512U);
      ASSERT_TRUE(blk != nullptr);
      ASSERT_TRUE(blk->data != nullptr);
      EXPECT_EQ(blk->capacity, 1024U);
      EXPECT_EQ(blk->size, 512U);
      EXPECT_FALSE(blk->pinned);
      std::memset(blk->data, static_cast<int>(i + 1U), blk->size);
      held.push_back(std::move(blk));
    }

    auto stats = pool->GetStats();
    EXPECT_EQ(stats.total_blocks, 4U);
    EXPECT_EQ(stats.block_capacity, 1024U);
    EXPECT_EQ(stats.in_use, 4U);
    EXPECT_EQ(stats.pool_hits, 4U);
    EXPECT_EQ(stats.fallback_allocs, 0U);

    // Exhausted pool -> fallback heap allocation
    {
      auto extra = pool->Acquire(256U);
      ASSERT_TRUE(extra != nullptr);
      ASSERT_TRUE(extra->data != nullptr);
      EXPECT_GE(extra->capacity, 256U);
      EXPECT_EQ(extra->size, 256U);
      std::memset(extra->data, 0xAB, 256U);
      EXPECT_EQ(extra->data[0], 0xABU);
      EXPECT_EQ(extra->data[255], 0xABU);

      auto stats_exhausted = pool->GetStats();
      EXPECT_EQ(stats_exhausted.in_use, 4U);
      EXPECT_EQ(stats_exhausted.fallback_allocs, 1U);
    }

    // Release two pooled blocks and re-acquire to confirm pool reuse
    held.pop_back();
    held.pop_back();
    EXPECT_EQ(pool->GetStats().in_use, 2U);

    auto reused1 = pool->Acquire(1024U);
    auto reused2 = pool->Acquire(128U);
    EXPECT_EQ(pool->GetStats().in_use, 4U);
    EXPECT_EQ(pool->GetStats().pool_hits, 6U);
    EXPECT_EQ(pool->GetStats().fallback_allocs, 1U);
  }

  // All pooled buffers left scope -> RAII auto-returned
  EXPECT_EQ(pool->GetStats().in_use, 0U);

  // Oversized request (> block_capacity) -> fallback heap allocation
  {
    auto big = pool->Acquire(4096U);
    ASSERT_TRUE(big != nullptr);
    ASSERT_TRUE(big->data != nullptr);
    EXPECT_GE(big->capacity, 4096U);
    EXPECT_EQ(big->size, 4096U);
    big->data[0] = 0x11U;
    big->data[4095] = 0x22U;
    EXPECT_EQ(pool->GetStats().in_use, 0U);
    EXPECT_EQ(pool->GetStats().fallback_allocs, 2U);
  }

  EXPECT_EQ(pool->GetStats().in_use, 0U);
}

TEST(BufferPoolTest, CustomAllocatorAndMultiThreadStress) {
  std::atomic<int> alloc_calls{0};
  std::atomic<int> free_calls{0};
  {
    auto custom_pool = BufferPool::Create(
        8U, 2048U, /*pinned=*/true,
        [&](size_t n) -> uint8_t* {
          alloc_calls.fetch_add(1, std::memory_order_relaxed);
          return new uint8_t[n];
        },
        [&](uint8_t* p) {
          free_calls.fetch_add(1, std::memory_order_relaxed);
          delete[] p;
        });

    auto blk = custom_pool->Acquire(100U);
    ASSERT_TRUE(blk != nullptr);
    EXPECT_TRUE(blk->pinned);
    blk.reset();
    EXPECT_EQ(custom_pool->GetStats().in_use, 0U);
  }
  EXPECT_EQ(alloc_calls.load(), 8);
  EXPECT_EQ(free_calls.load(), 8);

  // 8-thread contention stress test
  auto pool = BufferPool::Create(16U, 4096U);
  constexpr int kNumThreads = 8;
  constexpr int kItersPerThread = 1000;
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kItersPerThread; ++i) {
        // Mix of normal and oversized requests
        const size_t req_size =
            (i % 17 == 0) ? 6144U : static_cast<size_t>(256 + (i % 8) * 256);
        auto buf = pool->Acquire(req_size);
        ASSERT_TRUE(buf != nullptr);
        ASSERT_TRUE(buf->data != nullptr);
        EXPECT_GE(buf->capacity, req_size);
        const uint8_t tag = static_cast<uint8_t>((t * 31 + i) & 0xFF);
        buf->data[0] = tag;
        buf->data[req_size - 1U] = tag;
        EXPECT_EQ(buf->data[0], tag);
        EXPECT_EQ(buf->data[req_size - 1U], tag);
      }
    });
  }

  for (auto& th : threads) {
    th.join();
  }

  const auto stats = pool->GetStats();
  EXPECT_EQ(stats.in_use, 0U);
  EXPECT_GT(stats.pool_hits, 0U);
  EXPECT_GT(stats.fallback_allocs, 0U);
  EXPECT_EQ(stats.pool_hits + stats.fallback_allocs,
            static_cast<uint64_t>(kNumThreads * kItersPerThread));
}

TEST(BoundedQueueTest, RejectWhenFullPolicy) {
  BoundedQueue<int> q(4U, BackpressurePolicy::kRejectWhenFull);
  EXPECT_EQ(q.capacity(), 4U);

  for (int i = 1; i <= 4; ++i) {
    EXPECT_EQ(q.TryPush(i), PushStatus::kPushed);
  }
  EXPECT_EQ(q.size(), 4U);

  EXPECT_EQ(q.TryPush(5), PushStatus::kRejectedFull);
  EXPECT_EQ(q.TryPush(6), PushStatus::kRejectedFull);
  EXPECT_EQ(q.rejected_count(), 2U);
  EXPECT_EQ(q.dropped_count(), 0U);
  EXPECT_EQ(q.size(), 4U);

  for (int expected = 1; expected <= 4; ++expected) {
    int out = 0;
    ASSERT_TRUE(q.WaitPop(out));
    EXPECT_EQ(out, expected);
  }
  EXPECT_EQ(q.size(), 0U);
}

TEST(BoundedQueueTest, DropOldestPolicyPreservesNewest) {
  BoundedQueue<int> q(3U, BackpressurePolicy::kDropOldest);

  EXPECT_EQ(q.TryPush(10), PushStatus::kPushed);
  EXPECT_EQ(q.TryPush(20), PushStatus::kPushed);
  EXPECT_EQ(q.TryPush(30), PushStatus::kPushed);

  int dropped = -1;
  EXPECT_EQ(q.TryPush(40, &dropped), PushStatus::kDroppedOldestAndPushed);
  EXPECT_EQ(dropped, 10);
  EXPECT_EQ(q.dropped_count(), 1U);

  dropped = -1;
  EXPECT_EQ(q.TryPush(50, &dropped), PushStatus::kDroppedOldestAndPushed);
  EXPECT_EQ(dropped, 20);
  EXPECT_EQ(q.dropped_count(), 2U);
  EXPECT_EQ(q.rejected_count(), 0U);
  EXPECT_EQ(q.size(), 3U);

  int v = 0;
  ASSERT_TRUE(q.WaitPop(v));
  EXPECT_EQ(v, 30);
  ASSERT_TRUE(q.WaitPop(v));
  EXPECT_EQ(v, 40);
  ASSERT_TRUE(q.WaitPop(v));
  EXPECT_EQ(v, 50);
  EXPECT_EQ(q.size(), 0U);
}

TEST(BoundedQueueTest, MultiProducerMultiConsumerWithCleanShutdown) {
  BoundedQueue<uint64_t> q(16U, BackpressurePolicy::kRejectWhenFull);

  constexpr int kProducers = 4;
  constexpr int kConsumers = 4;
  constexpr int kItemsPerProducer = 500;

  std::atomic<uint64_t> accepted_count{0};
  std::atomic<uint64_t> accepted_sum{0};
  std::atomic<uint64_t> consumed_count{0};
  std::atomic<uint64_t> consumed_sum{0};

  std::vector<std::thread> consumers;
  consumers.reserve(kConsumers);
  for (int c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&]() {
      uint64_t val = 0;
      while (q.WaitPop(val)) {
        consumed_count.fetch_add(1U, std::memory_order_relaxed);
        consumed_sum.fetch_add(val, std::memory_order_relaxed);
      }
    });
  }

  std::vector<std::thread> producers;
  producers.reserve(kProducers);
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p]() {
      for (int i = 1; i <= kItemsPerProducer; ++i) {
        const uint64_t val =
            static_cast<uint64_t>(p) * 10000U + static_cast<uint64_t>(i);
        // Retry bounded times on full so we test both contention and delivery.
        PushStatus st = PushStatus::kRejectedFull;
        for (int attempt = 0; attempt < 10; ++attempt) {
          st = q.TryPush(val);
          if (st == PushStatus::kPushed) {
            accepted_count.fetch_add(1U, std::memory_order_relaxed);
            accepted_sum.fetch_add(val, std::memory_order_relaxed);
            break;
          }
          std::this_thread::yield();
        }
      }
    });
  }

  for (auto& th : producers) {
    th.join();
  }

  q.Shutdown();
  EXPECT_TRUE(q.is_closed());
  EXPECT_EQ(q.TryPush(999999U), PushStatus::kClosed);

  for (auto& th : consumers) {
    th.join();
  }

  EXPECT_GT(accepted_count.load(), 0U);
  EXPECT_EQ(consumed_count.load(), accepted_count.load());
  EXPECT_EQ(consumed_sum.load(), accepted_sum.load());
  EXPECT_EQ(q.size(), 0U);

  // Verify WaitPop on empty closed queue returns false immediately.
  uint64_t dummy = 0;
  EXPECT_FALSE(q.WaitPop(dummy));
}

TEST(BoundedQueueTest, PopBatchCoalescingTimeoutAndDrain) {
  BoundedQueue<int> q(16U, BackpressurePolicy::kRejectWhenFull);

  // 1. Immediate full batch when enough items are already queued.
  for (int i = 1; i <= 6; ++i) {
    ASSERT_EQ(q.TryPush(i), PushStatus::kPushed);
  }
  std::vector<int> batch;
  const size_t n1 = q.PopBatch(4U, 50000U, batch);
  ASSERT_EQ(n1, 4U);
  ASSERT_EQ(batch.size(), 4U);
  EXPECT_EQ(batch[0], 1);
  EXPECT_EQ(batch[1], 2);
  EXPECT_EQ(batch[2], 3);
  EXPECT_EQ(batch[3], 4);
  EXPECT_EQ(q.size(), 2U);

  // 2. Coalescing across producer arrival within max_wait_us window.
  // Queue currently holds {5, 6}; producer adds {7, 8} shortly after.
  std::thread producer([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    (void)q.TryPush(7);
    (void)q.TryPush(8);
  });
  const size_t n2 = q.PopBatch(4U, 200000U, batch);
  producer.join();
  ASSERT_EQ(n2, 4U);
  ASSERT_EQ(batch.size(), 4U);
  EXPECT_EQ(batch[0], 5);
  EXPECT_EQ(batch[1], 6);
  EXPECT_EQ(batch[2], 7);
  EXPECT_EQ(batch[3], 8);
  EXPECT_EQ(q.size(), 0U);

  // 3. Timeout returns partial batch when fewer than max_batch items arrive.
  ASSERT_EQ(q.TryPush(9), PushStatus::kPushed);
  const auto t0 = std::chrono::steady_clock::now();
  const size_t n3 = q.PopBatch(4U, 15000U, batch);
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0)
          .count();
  ASSERT_EQ(n3, 1U);
  ASSERT_EQ(batch.size(), 1U);
  EXPECT_EQ(batch[0], 9);
  EXPECT_GE(elapsed_ms, 5);

  // 4. Shutdown wakes coalescing PopBatch promptly and drains remaining items.
  ASSERT_EQ(q.TryPush(10), PushStatus::kPushed);
  ASSERT_EQ(q.TryPush(11), PushStatus::kPushed);
  std::vector<int> drained;
  size_t drained_n = 0;
  std::thread consumer([&]() {
    drained_n = q.PopBatch(4U, 5000000U, drained);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  q.Shutdown();
  consumer.join();

  ASSERT_EQ(drained_n, 2U);
  ASSERT_EQ(drained.size(), 2U);
  EXPECT_EQ(drained[0], 10);
  EXPECT_EQ(drained[1], 11);

  // Empty closed queue returns 0 immediately.
  EXPECT_EQ(q.PopBatch(4U, 50000U, batch), 0U);
  EXPECT_TRUE(batch.empty());
}
