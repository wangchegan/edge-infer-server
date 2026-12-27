#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "edge_infer/types.hpp"

namespace edge_infer {

constexpr uint32_t kShmArenaMagic = 0x4549534DU;  // 'EISM'
constexpr uint32_t kShmArenaVersion = 1U;
constexpr size_t kShmHeaderBytes = 4096U;
constexpr uint32_t kShmMaxSlots = 512U;

// POSIX Shared Memory Arena (shm_open + mmap) for zero-copy local IPC.
// Layout:
//   [0 .. 4095]   ShmArenaHeader + atomic slot states (0 = FREE, 1 = ALLOCATED)
//   [4096 .. end] num_slots contiguous payload buffers of size slot_bytes each
//
// Server calls Create() and owns shm_unlink() on Close()/destructor.
// Clients call Attach() to map the same POSIX SHM segment, acquire a free slot
// atomically, write the frame in-place, and send a 29-byte ShmInferDescriptor
// over AF_UNIX. Server wraps the slot in a zero-copy PooledBufferPtr whose
// custom deleter atomically releases the slot after inference completes.
class ShmArena : public std::enable_shared_from_this<ShmArena> {
 public:
  ShmArena() = default;
  ~ShmArena();

  ShmArena(const ShmArena&) = delete;
  ShmArena& operator=(const ShmArena&) = delete;

  // Creates (or recreates) a POSIX shared memory arena (Linux only).
  // `name` should start with '/' (auto-prefixed if missing).
  bool Create(const std::string& name, size_t num_slots, size_t slot_bytes);

  // Attaches to an existing POSIX shared memory arena created by the server.
  bool Attach(const std::string& name);

  void Close();

  bool valid() const { return base_ != nullptr; }
  bool is_owner() const { return owner_; }
  bool cuda_registered() const { return cuda_registered_; }
  const std::string& name() const { return name_; }
  uint32_t num_slots() const { return num_slots_; }
  uint32_t slot_bytes() const { return slot_bytes_; }
  uint64_t generation() const { return generation_; }

  // Atomically claims a free slot (0 -> 1). Returns false if all slots busy.
  bool AcquireSlot(uint32_t* out_slot_id);

  // Atomically releases a claimed slot (1 -> 0).
  void ReleaseSlot(uint32_t slot_id);

  // Checks if slot_id is valid and currently marked ALLOCATED (1).
  bool IsSlotAllocated(uint32_t slot_id) const;

  // Direct pointer to slot payload memory (nullptr if invalid).
  uint8_t* SlotData(uint32_t slot_id);
  const uint8_t* SlotData(uint32_t slot_id) const;

  // Wraps an already-allocated slot as a zero-copy PooledBufferPtr.
  // When the returned shared_ptr is destroyed, ReleaseSlot(slot_id) is called
  // automatically (holding a shared_ptr to this arena to keep mmap alive).
  PooledBufferPtr WrapAllocatedSlot(uint32_t slot_id, size_t data_bytes);

 private:
  std::string name_;
  int fd_ = -1;
  uint8_t* base_ = nullptr;
  size_t total_bytes_ = 0;
  uint32_t num_slots_ = 0;
  uint32_t slot_bytes_ = 0;
  uint64_t generation_ = 0;
  bool owner_ = false;
  bool cuda_registered_ = false;
  std::atomic<uint32_t> alloc_cursor_{0};
};

}  // namespace edge_infer
