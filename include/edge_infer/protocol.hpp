#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "edge_infer/types.hpp"

namespace edge_infer {

// Binary wire frame layout (little-endian):
//   [0..1]   uint16_t magic      = 0x4549 ('E','I')
//   [2]      uint8_t  version    = 1
//   [3]      uint8_t  msg_type   (MsgType)
//   [4..7]   uint32_t seq_id
//   [8..11]  uint32_t body_len
//   [12..12+body_len-1] payload
//   [12+body_len..12+body_len+3] uint32_t crc32 (over header[0..11] + payload)
constexpr uint16_t kFrameMagic = 0x4549;
constexpr uint8_t kProtoVersion = 1;
constexpr size_t kFrameHeaderSize = 12;
constexpr size_t kFrameTrailerSize = 4;
constexpr size_t kMaxFrameBodySize = 32U * 1024U * 1024U;

enum class MsgType : uint8_t {
  kInferRequest = 1,
  kInferResponse = 2,
  kPing = 3,
  kPong = 4,
  kError = 5,
  kShmInferRequest = 6,  // Zero-copy SHM descriptor over AF_UNIX UDS
};

// Fixed-size control payload for kShmInferRequest (29 bytes wire body).
struct ShmInferDescriptor {
  uint32_t slot_id = 0;
  int32_t width = 0;
  int32_t height = 0;
  int32_t channels = 3;
  PixelFormat format = PixelFormat::kBgr888;
  uint32_t data_bytes = 0;
  uint64_t generation = 0;
};

struct Frame {
  MsgType type = MsgType::kError;
  uint32_t seq_id = 0;
  std::vector<uint8_t> body;
};

uint32_t ComputeCrc32(const uint8_t* data, size_t len);

std::vector<uint8_t> EncodeFrame(MsgType type, uint32_t seq_id,
                                 const uint8_t* body, size_t body_len);

inline std::vector<uint8_t> EncodeFrame(MsgType type, uint32_t seq_id,
                                        const std::vector<uint8_t>& body) {
  return EncodeFrame(type, seq_id, body.empty() ? nullptr : body.data(),
                     body.size());
}

// Payload serialization for kInferRequest / kInferResponse
std::vector<uint8_t> EncodeInferRequestBody(const InferRequest& req);
bool DecodeInferRequestBody(const uint8_t* data, size_t len, uint32_t seq_id,
                            InferRequest* out_req);

std::vector<uint8_t> EncodeInferResponseBody(const InferResult& res);
bool DecodeInferResponseBody(const uint8_t* data, size_t len,
                             InferResult* out_res);

std::vector<uint8_t> EncodeShmInferRequestBody(const ShmInferDescriptor& desc);
bool DecodeShmInferRequestBody(const uint8_t* data, size_t len,
                               ShmInferDescriptor* out_desc);

// Incremental stream decoder resilient to TCP coalescing, fragmentation,
// corrupted CRC, oversize payloads, and garbage bytes (magic resync).
class FrameDecoder {
 public:
  explicit FrameDecoder(size_t max_body_size = kMaxFrameBodySize);

  // Feeds incoming bytes and appends all valid complete frames to out_frames.
  // Returns number of newly decoded frames.
  size_t Feed(const uint8_t* data, size_t len, std::vector<Frame>& out_frames);

  void Reset();

  size_t buffered_bytes() const { return buffer_.size() - read_offset_; }
  uint64_t crc_errors() const { return crc_errors_; }
  uint64_t oversize_errors() const { return oversize_errors_; }
  uint64_t version_errors() const { return version_errors_; }
  uint64_t resync_count() const { return resync_count_; }

 private:
  void CompactIfNeeded();

  size_t max_body_size_;
  std::vector<uint8_t> buffer_;
  size_t read_offset_ = 0;

  uint64_t crc_errors_ = 0;
  uint64_t oversize_errors_ = 0;
  uint64_t version_errors_ = 0;
  uint64_t resync_count_ = 0;
};

}  // namespace edge_infer
