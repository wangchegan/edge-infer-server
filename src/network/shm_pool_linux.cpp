#include "edge_infer/shm_pool.hpp"

#ifdef __linux__

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef EDGE_INFER_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

#include <cerrno>
#include <chrono>
#include <cstring>
#include <limits>
#include <utility>

#include "edge_infer/logger.hpp"

namespace edge_infer {
namespace {

struct ShmControlBlock {
  uint32_t magic;
  uint32_t version;
  uint32_t num_slots;
  uint32_t slot_bytes;
  uint64_t generation;
  uint32_t slot_states[kShmMaxSlots];  // 0 = FREE, 1 = ALLOCATED (__atomic_*)
};
static_assert(sizeof(ShmControlBlock) <= kShmHeaderBytes,
              "ShmControlBlock exceeds page");

bool NormalizeShmName(const std::string& raw, std::string& out) {
  if (raw.empty()) {
    return false;
  }
  std::string norm = (raw[0] == '/') ? raw : ("/" + raw);
  if (norm.size() < 2U || norm.size() > 255U) {
    return false;
  }
  if (norm.find('/', 1U) != std::string::npos) {
    return false;
  }
  if (norm == "/." || norm == "/..") {
    return false;
  }
  out = std::move(norm);
  return true;
}

}  // namespace

ShmArena::~ShmArena() { Close(); }

bool ShmArena::Create(const std::string& name, size_t num_slots,
                      size_t slot_bytes) {
  std::string norm_name;
  if (!NormalizeShmName(name, norm_name)) {
    EI_LOG_ERROR("ShmArena::Create: invalid POSIX SHM name: '" << name << "'");
    return false;
  }
  if (num_slots < 1U || num_slots > kShmMaxSlots || slot_bytes < 64U ||
      slot_bytes > std::numeric_limits<uint32_t>::max()) {
    EI_LOG_ERROR("ShmArena::Create: invalid geometry (slots="
                 << num_slots << ", slot_bytes=" << slot_bytes << ")");
    return false;
  }
  if (num_slots >
      (std::numeric_limits<size_t>::max() - kShmHeaderBytes) / slot_bytes) {
    EI_LOG_ERROR("ShmArena::Create: total SHM size overflow");
    return false;
  }
  const size_t total_bytes = kShmHeaderBytes + num_slots * slot_bytes;
  if (total_bytes > static_cast<size_t>(std::numeric_limits<off_t>::max())) {
    EI_LOG_ERROR("ShmArena::Create: total SHM size exceeds off_t limit");
    return false;
  }

  Close();

  // Remove any stale segment left over from a previous crashed run.
  if (::shm_unlink(norm_name.c_str()) < 0 && errno != ENOENT) {
    EI_LOG_WARN("ShmArena::Create: stale shm_unlink(" << norm_name
                << ") failed: " << std::strerror(errno));
  }

  const int fd =
      ::shm_open(norm_name.c_str(), O_CREAT | O_RDWR | O_EXCL, 0600);
  if (fd < 0) {
    EI_LOG_ERROR("ShmArena::Create: shm_open(" << norm_name
                 << ") failed: " << std::strerror(errno));
    return false;
  }
  (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);

  if (::ftruncate(fd, static_cast<off_t>(total_bytes)) < 0) {
    EI_LOG_ERROR("ShmArena::Create: ftruncate(" << norm_name << ", "
                 << total_bytes << ") failed: " << std::strerror(errno));
    ::close(fd);
    (void)::shm_unlink(norm_name.c_str());
    return false;
  }

  void* mapped = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    EI_LOG_ERROR("ShmArena::Create: mmap(" << norm_name
                 << ") failed: " << std::strerror(errno));
    ::close(fd);
    (void)::shm_unlink(norm_name.c_str());
    return false;
  }

  std::memset(mapped, 0, kShmHeaderBytes);

  const uint64_t ticks = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t pid_bits = static_cast<uint64_t>(::getpid()) << 32;
  const uint64_t gen = (ticks ^ pid_bits) | 1ULL;

  auto* hdr = reinterpret_cast<ShmControlBlock*>(mapped);
  hdr->version = kShmArenaVersion;
  hdr->num_slots = static_cast<uint32_t>(num_slots);
  hdr->slot_bytes = static_cast<uint32_t>(slot_bytes);
  hdr->generation = gen;
  __atomic_store_n(&hdr->magic, kShmArenaMagic, __ATOMIC_RELEASE);

  name_ = std::move(norm_name);
  fd_ = fd;
  base_ = static_cast<uint8_t*>(mapped);
  total_bytes_ = total_bytes;
  num_slots_ = static_cast<uint32_t>(num_slots);
  slot_bytes_ = static_cast<uint32_t>(slot_bytes);
  generation_ = gen;
  owner_ = true;
  cuda_registered_ = false;
  alloc_cursor_.store(0U, std::memory_order_relaxed);

#ifdef EDGE_INFER_ENABLE_CUDA
  const cudaError_t reg_err =
      ::cudaHostRegister(base_, total_bytes_, cudaHostRegisterPortable);
  if (reg_err == cudaSuccess) {
    cuda_registered_ = true;
  } else {
    (void)::cudaGetLastError();
    EI_LOG_INFO("ShmArena(" << name_ << "): cudaHostRegister unavailable ("
                            << ::cudaGetErrorString(reg_err)
                            << "); using standard pageable SHM mmap");
  }
#endif

  return true;
}

bool ShmArena::Attach(const std::string& name) {
  std::string norm_name;
  if (!NormalizeShmName(name, norm_name)) {
    EI_LOG_ERROR("ShmArena::Attach: invalid POSIX SHM name: '" << name << "'");
    return false;
  }

  Close();

  const int fd = ::shm_open(norm_name.c_str(), O_RDWR, 0);
  if (fd < 0) {
    EI_LOG_ERROR("ShmArena::Attach: shm_open(" << norm_name
                 << ") failed: " << std::strerror(errno));
    return false;
  }
  (void)::fcntl(fd, F_SETFD, FD_CLOEXEC);

  struct stat st {};
  if (::fstat(fd, &st) < 0 || st.st_size < 0 ||
      static_cast<size_t>(st.st_size) < kShmHeaderBytes) {
    EI_LOG_ERROR("ShmArena::Attach: fstat(" << norm_name
                 << ") invalid size or error");
    ::close(fd);
    return false;
  }

  const size_t file_bytes = static_cast<size_t>(st.st_size);
  void* mapped = ::mmap(nullptr, file_bytes, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, 0);
  if (mapped == MAP_FAILED) {
    EI_LOG_ERROR("ShmArena::Attach: mmap(" << norm_name
                 << ") failed: " << std::strerror(errno));
    ::close(fd);
    return false;
  }

  const auto* hdr = reinterpret_cast<const ShmControlBlock*>(mapped);
  const uint32_t magic = __atomic_load_n(&hdr->magic, __ATOMIC_ACQUIRE);
  if (magic != kShmArenaMagic || hdr->version != kShmArenaVersion ||
      hdr->num_slots < 1U || hdr->num_slots > kShmMaxSlots ||
      hdr->slot_bytes < 64U) {
    EI_LOG_ERROR("ShmArena::Attach(" << norm_name
                                     << "): invalid SHM control header");
    (void)::munmap(mapped, file_bytes);
    ::close(fd);
    return false;
  }

  const uint64_t expected_total =
      static_cast<uint64_t>(kShmHeaderBytes) +
      static_cast<uint64_t>(hdr->num_slots) *
          static_cast<uint64_t>(hdr->slot_bytes);
  if (static_cast<uint64_t>(file_bytes) < expected_total) {
    EI_LOG_ERROR("ShmArena::Attach(" << norm_name
                                     << "): mapped size smaller than header");
    (void)::munmap(mapped, file_bytes);
    ::close(fd);
    return false;
  }

  name_ = std::move(norm_name);
  fd_ = fd;
  base_ = static_cast<uint8_t*>(mapped);
  total_bytes_ = file_bytes;
  num_slots_ = hdr->num_slots;
  slot_bytes_ = hdr->slot_bytes;
  generation_ = hdr->generation;
  owner_ = false;
  cuda_registered_ = false;
  alloc_cursor_.store(0U, std::memory_order_relaxed);
  return true;
}

void ShmArena::Close() {
  if (base_ != nullptr) {
#ifdef EDGE_INFER_ENABLE_CUDA
    if (cuda_registered_) {
      (void)::cudaHostUnregister(base_);
      cuda_registered_ = false;
    }
#endif
    (void)::munmap(base_, total_bytes_);
    base_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  if (owner_ && !name_.empty()) {
    (void)::shm_unlink(name_.c_str());
  }
  name_.clear();
  total_bytes_ = 0;
  num_slots_ = 0;
  slot_bytes_ = 0;
  generation_ = 0;
  owner_ = false;
  cuda_registered_ = false;
}

bool ShmArena::AcquireSlot(uint32_t* out_slot_id) {
  if (!valid() || out_slot_id == nullptr || num_slots_ == 0U) {
    return false;
  }
  auto* hdr = reinterpret_cast<ShmControlBlock*>(base_);
  const uint32_t start =
      alloc_cursor_.fetch_add(1U, std::memory_order_relaxed) % num_slots_;
  for (uint32_t offset = 0; offset < num_slots_; ++offset) {
    const uint32_t idx = (start + offset) % num_slots_;
    uint32_t expected_zero = 0U;
    if (__atomic_compare_exchange_n(&hdr->slot_states[idx], &expected_zero, 1U,
                                    false, __ATOMIC_ACQ_REL,
                                    __ATOMIC_RELAXED)) {
      *out_slot_id = idx;
      return true;
    }
  }
  return false;
}

void ShmArena::ReleaseSlot(uint32_t slot_id) {
  if (!valid() || slot_id >= num_slots_) {
    return;
  }
  auto* hdr = reinterpret_cast<ShmControlBlock*>(base_);
  __atomic_store_n(&hdr->slot_states[slot_id], 0U, __ATOMIC_RELEASE);
}

bool ShmArena::IsSlotAllocated(uint32_t slot_id) const {
  if (!valid() || slot_id >= num_slots_) {
    return false;
  }
  const auto* hdr = reinterpret_cast<const ShmControlBlock*>(base_);
  return __atomic_load_n(&hdr->slot_states[slot_id], __ATOMIC_ACQUIRE) == 1U;
}

uint8_t* ShmArena::SlotData(uint32_t slot_id) {
  if (!valid() || slot_id >= num_slots_) {
    return nullptr;
  }
  return base_ + kShmHeaderBytes +
         static_cast<size_t>(slot_id) * static_cast<size_t>(slot_bytes_);
}

const uint8_t* ShmArena::SlotData(uint32_t slot_id) const {
  if (!valid() || slot_id >= num_slots_) {
    return nullptr;
  }
  return base_ + kShmHeaderBytes +
         static_cast<size_t>(slot_id) * static_cast<size_t>(slot_bytes_);
}

PooledBufferPtr ShmArena::WrapAllocatedSlot(uint32_t slot_id,
                                            size_t data_bytes) {
  if (!valid() || slot_id >= num_slots_ ||
      data_bytes > static_cast<size_t>(slot_bytes_)) {
    return nullptr;
  }
  uint8_t* ptr = SlotData(slot_id);
  if (ptr == nullptr) {
    return nullptr;
  }
  auto self = shared_from_this();
  auto* blk = new BufferBlock{ptr, static_cast<size_t>(slot_bytes_), data_bytes,
                              cuda_registered_};
  return PooledBufferPtr(
      blk, [self = std::move(self), slot_id](BufferBlock* b) {
        self->ReleaseSlot(slot_id);
        delete b;
      });
}

}  // namespace edge_infer

#else  // !defined(__linux__)

namespace edge_infer {

ShmArena::~ShmArena() { Close(); }

bool ShmArena::Create(const std::string& name, size_t num_slots,
                      size_t slot_bytes) {
  (void)name;
  (void)num_slots;
  (void)slot_bytes;
  return false;
}

bool ShmArena::Attach(const std::string& name) {
  (void)name;
  return false;
}

void ShmArena::Close() {
  name_.clear();
  fd_ = -1;
  base_ = nullptr;
  total_bytes_ = 0;
  num_slots_ = 0;
  slot_bytes_ = 0;
  generation_ = 0;
  owner_ = false;
  cuda_registered_ = false;
}

bool ShmArena::AcquireSlot(uint32_t* out_slot_id) {
  (void)out_slot_id;
  return false;
}

void ShmArena::ReleaseSlot(uint32_t slot_id) { (void)slot_id; }

bool ShmArena::IsSlotAllocated(uint32_t slot_id) const {
  (void)slot_id;
  return false;
}

uint8_t* ShmArena::SlotData(uint32_t slot_id) {
  (void)slot_id;
  return nullptr;
}

const uint8_t* ShmArena::SlotData(uint32_t slot_id) const {
  (void)slot_id;
  return nullptr;
}

PooledBufferPtr ShmArena::WrapAllocatedSlot(uint32_t slot_id,
                                            size_t data_bytes) {
  (void)slot_id;
  (void)data_bytes;
  return nullptr;
}

}  // namespace edge_infer

#endif  // __linux__
