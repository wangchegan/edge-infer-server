#include "edge_infer/protocol.hpp"

#include <array>
#include <cstring>
#include <limits>
#include <utility>

namespace edge_infer {
namespace {

static_assert(sizeof(float) == 4, "IEEE-754 32-bit float required");
static_assert(sizeof(double) == 8, "IEEE-754 64-bit double required");

constexpr uint8_t kMagicLo = static_cast<uint8_t>(kFrameMagic & 0xFFU);
constexpr uint8_t kMagicHi = static_cast<uint8_t>((kFrameMagic >> 8) & 0xFFU);

constexpr size_t kInferRequestBodyHeaderSize = 17;   // 3*i32 + u8 + u32
constexpr size_t kShmInferDescriptorSize = 29;       // u32 + 3*i32 + u8 + u32 + u64
constexpr size_t kInferResponseFixedHeaderSize = 48; // u64 + i32 + 4*f64 + u32
constexpr size_t kDetectionFixedSize = 28;           // 5*f32 + i32 + u32
constexpr size_t kKeypointSize = 12;                 // 3*f32
constexpr int32_t kMaxImageDim = 65536;
constexpr int32_t kMaxImageChannels = 16;

constexpr std::array<uint32_t, 256> MakeCrc32Table() {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) {
      if ((c & 1U) != 0U) {
        c = 0xEDB88320U ^ (c >> 1);
      } else {
        c >>= 1;
      }
    }
    table[i] = c;
  }
  return table;
}

constexpr std::array<uint32_t, 256> kCrc32Table = MakeCrc32Table();

void AppendU16Le(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
}

void AppendU32Le(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

void AppendI32Le(std::vector<uint8_t>& out, int32_t v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  AppendU32Le(out, u);
}

void AppendU64Le(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFU));
  }
}

void AppendF32Le(std::vector<uint8_t>& out, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  AppendU32Le(out, u);
}

void AppendF64Le(std::vector<uint8_t>& out, double v) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  AppendU64Le(out, u);
}

uint16_t ReadU16Le(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t ReadU32Le(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

int32_t ReadI32Le(const uint8_t* p) {
  const uint32_t u = ReadU32Le(p);
  int32_t v = 0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

uint64_t ReadU64Le(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= (static_cast<uint64_t>(p[i]) << (i * 8));
  }
  return v;
}

float ReadF32Le(const uint8_t* p) {
  const uint32_t u = ReadU32Le(p);
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

double ReadF64Le(const uint8_t* p) {
  const uint64_t u = ReadU64Le(p);
  double v = 0.0;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

class ByteReader {
 public:
  ByteReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

  size_t Remaining() const { return len_ - pos_; }
  bool Has(size_t n) const { return n <= len_ - pos_; }

  bool ReadU8(uint8_t& out) {
    if (!Has(1)) return false;
    out = data_[pos_++];
    return true;
  }

  bool ReadU32(uint32_t& out) {
    if (!Has(4)) return false;
    out = ReadU32Le(data_ + pos_);
    pos_ += 4;
    return true;
  }

  bool ReadI32(int32_t& out) {
    if (!Has(4)) return false;
    out = ReadI32Le(data_ + pos_);
    pos_ += 4;
    return true;
  }

  bool ReadU64(uint64_t& out) {
    if (!Has(8)) return false;
    out = ReadU64Le(data_ + pos_);
    pos_ += 8;
    return true;
  }

  bool ReadF32(float& out) {
    if (!Has(4)) return false;
    out = ReadF32Le(data_ + pos_);
    pos_ += 4;
    return true;
  }

  bool ReadF64(double& out) {
    if (!Has(8)) return false;
    out = ReadF64Le(data_ + pos_);
    pos_ += 8;
    return true;
  }

  bool ReadBytes(size_t n, const uint8_t*& out_ptr) {
    if (!Has(n)) return false;
    out_ptr = data_ + pos_;
    pos_ += n;
    return true;
  }

 private:
  const uint8_t* data_;
  size_t len_;
  size_t pos_ = 0;
};

}  // namespace

uint32_t ComputeCrc32(const uint8_t* data, size_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  if (data != nullptr) {
    for (size_t i = 0; i < len; ++i) {
      crc = kCrc32Table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
  }
  return crc ^ 0xFFFFFFFFU;
}

std::vector<uint8_t> EncodeFrame(MsgType type, uint32_t seq_id,
                                 const uint8_t* body, size_t body_len) {
  if (body == nullptr) {
    body_len = 0;
  }
  if (body_len > std::numeric_limits<uint32_t>::max()) {
    return {};
  }

  std::vector<uint8_t> frame;
  frame.reserve(kFrameHeaderSize + body_len + kFrameTrailerSize);

  AppendU16Le(frame, kFrameMagic);
  frame.push_back(kProtoVersion);
  frame.push_back(static_cast<uint8_t>(type));
  AppendU32Le(frame, seq_id);
  AppendU32Le(frame, static_cast<uint32_t>(body_len));

  if (body_len > 0) {
    frame.insert(frame.end(), body, body + body_len);
  }

  const uint32_t crc = ComputeCrc32(frame.data(), frame.size());
  AppendU32Le(frame, crc);
  return frame;
}

std::vector<uint8_t> EncodeInferRequestBody(const InferRequest& req) {
  const uint8_t* payload = req.payload_data();
  const size_t payload_len = (payload != nullptr) ? req.payload_size() : 0;
  if (payload_len > std::numeric_limits<uint32_t>::max()) {
    return {};
  }

  std::vector<uint8_t> out;
  out.reserve(kInferRequestBodyHeaderSize + payload_len);
  AppendI32Le(out, req.width);
  AppendI32Le(out, req.height);
  AppendI32Le(out, req.channels);
  out.push_back(static_cast<uint8_t>(req.format));
  AppendU32Le(out, static_cast<uint32_t>(payload_len));
  if (payload_len > 0) {
    out.insert(out.end(), payload, payload + payload_len);
  }
  return out;
}

bool DecodeInferRequestBody(const uint8_t* data, size_t len, uint32_t seq_id,
                            InferRequest* out_req) {
  if (data == nullptr || out_req == nullptr || len < kInferRequestBodyHeaderSize) {
    return false;
  }

  ByteReader reader(data, len);
  int32_t width = 0;
  int32_t height = 0;
  int32_t channels = 0;
  uint8_t format_raw = 0;
  uint32_t payload_len = 0;

  if (!reader.ReadI32(width) || !reader.ReadI32(height) ||
      !reader.ReadI32(channels) || !reader.ReadU8(format_raw) ||
      !reader.ReadU32(payload_len)) {
    return false;
  }

  if (width <= 0 || height <= 0 || channels <= 0 ||
      width > kMaxImageDim || height > kMaxImageDim ||
      channels > kMaxImageChannels) {
    return false;
  }
  if (format_raw > static_cast<uint8_t>(PixelFormat::kRawNchwFp32)) {
    return false;
  }
  if (static_cast<size_t>(payload_len) != reader.Remaining() ||
      static_cast<size_t>(payload_len) > kMaxFrameBodySize) {
    return false;
  }

  const uint8_t* payload_ptr = nullptr;
  if (!reader.ReadBytes(payload_len, payload_ptr)) {
    return false;
  }

  InferRequest req;
  req.seq_id = static_cast<uint64_t>(seq_id);
  req.width = width;
  req.height = height;
  req.channels = channels;
  req.format = static_cast<PixelFormat>(format_raw);
  req.pooled_payload.reset();
  if (payload_len > 0) {
    req.owned_payload.assign(payload_ptr, payload_ptr + payload_len);
  }

  *out_req = std::move(req);
  return true;
}

std::vector<uint8_t> EncodeInferResponseBody(const InferResult& res) {
  if (res.error_msg.size() > std::numeric_limits<uint32_t>::max() ||
      res.detections.size() > std::numeric_limits<uint32_t>::max()) {
    return {};
  }

  size_t total_size =
      kInferResponseFixedHeaderSize + res.error_msg.size() + sizeof(uint32_t);
  for (const auto& det : res.detections) {
    if (det.keypoints.size() > std::numeric_limits<uint32_t>::max()) {
      return {};
    }
    total_size += kDetectionFixedSize + det.keypoints.size() * kKeypointSize;
  }

  std::vector<uint8_t> out;
  out.reserve(total_size);

  AppendU64Le(out, res.seq_id);
  AppendI32Le(out, static_cast<int32_t>(res.status));
  AppendF64Le(out, res.preproc_ms);
  AppendF64Le(out, res.infer_ms);
  AppendF64Le(out, res.postproc_ms);
  AppendF64Le(out, res.total_ms);

  AppendU32Le(out, static_cast<uint32_t>(res.error_msg.size()));
  if (!res.error_msg.empty()) {
    const auto* err_bytes =
        reinterpret_cast<const uint8_t*>(res.error_msg.data());
    out.insert(out.end(), err_bytes, err_bytes + res.error_msg.size());
  }

  AppendU32Le(out, static_cast<uint32_t>(res.detections.size()));
  for (const auto& det : res.detections) {
    AppendF32Le(out, det.x1);
    AppendF32Le(out, det.y1);
    AppendF32Le(out, det.x2);
    AppendF32Le(out, det.y2);
    AppendF32Le(out, det.score);
    AppendI32Le(out, det.class_id);
    AppendU32Le(out, static_cast<uint32_t>(det.keypoints.size()));
    for (const auto& kp : det.keypoints) {
      AppendF32Le(out, kp.x);
      AppendF32Le(out, kp.y);
      AppendF32Le(out, kp.score);
    }
  }

  return out;
}

bool DecodeInferResponseBody(const uint8_t* data, size_t len,
                             InferResult* out_res) {
  if (data == nullptr || out_res == nullptr ||
      len < kInferResponseFixedHeaderSize + sizeof(uint32_t)) {
    return false;
  }

  ByteReader reader(data, len);
  InferResult res;
  int32_t status_raw = 0;
  uint32_t err_len = 0;

  if (!reader.ReadU64(res.seq_id) || !reader.ReadI32(status_raw) ||
      !reader.ReadF64(res.preproc_ms) || !reader.ReadF64(res.infer_ms) ||
      !reader.ReadF64(res.postproc_ms) || !reader.ReadF64(res.total_ms) ||
      !reader.ReadU32(err_len)) {
    return false;
  }

  if (status_raw < static_cast<int32_t>(StatusCode::kOk) ||
      status_raw > static_cast<int32_t>(StatusCode::kNotSupported)) {
    return false;
  }
  res.status = static_cast<StatusCode>(status_raw);

  const uint8_t* err_ptr = nullptr;
  if (!reader.ReadBytes(err_len, err_ptr)) {
    return false;
  }
  if (err_len > 0) {
    res.error_msg.assign(reinterpret_cast<const char*>(err_ptr), err_len);
  }

  uint32_t det_count = 0;
  if (!reader.ReadU32(det_count)) {
    return false;
  }
  if (det_count > reader.Remaining() / kDetectionFixedSize) {
    return false;
  }

  res.detections.reserve(det_count);
  for (uint32_t i = 0; i < det_count; ++i) {
    Detection det;
    uint32_t kpt_count = 0;
    if (!reader.ReadF32(det.x1) || !reader.ReadF32(det.y1) ||
        !reader.ReadF32(det.x2) || !reader.ReadF32(det.y2) ||
        !reader.ReadF32(det.score) || !reader.ReadI32(det.class_id) ||
        !reader.ReadU32(kpt_count)) {
      return false;
    }

    if (kpt_count > reader.Remaining() / kKeypointSize) {
      return false;
    }
    det.keypoints.reserve(kpt_count);
    for (uint32_t k = 0; k < kpt_count; ++k) {
      Keypoint kp;
      if (!reader.ReadF32(kp.x) || !reader.ReadF32(kp.y) ||
          !reader.ReadF32(kp.score)) {
        return false;
      }
      det.keypoints.push_back(kp);
    }
    res.detections.push_back(std::move(det));
  }

  if (reader.Remaining() != 0) {
    return false;
  }

  *out_res = std::move(res);
  return true;
}

std::vector<uint8_t> EncodeShmInferRequestBody(const ShmInferDescriptor& desc) {
  std::vector<uint8_t> out;
  out.reserve(kShmInferDescriptorSize);
  AppendU32Le(out, desc.slot_id);
  AppendI32Le(out, desc.width);
  AppendI32Le(out, desc.height);
  AppendI32Le(out, desc.channels);
  out.push_back(static_cast<uint8_t>(desc.format));
  AppendU32Le(out, desc.data_bytes);
  AppendU64Le(out, desc.generation);
  return out;
}

bool DecodeShmInferRequestBody(const uint8_t* data, size_t len,
                               ShmInferDescriptor* out_desc) {
  if (data == nullptr || out_desc == nullptr || len != kShmInferDescriptorSize) {
    return false;
  }

  ByteReader reader(data, len);
  ShmInferDescriptor desc{};
  uint8_t format_raw = 0;

  if (!reader.ReadU32(desc.slot_id) || !reader.ReadI32(desc.width) ||
      !reader.ReadI32(desc.height) || !reader.ReadI32(desc.channels) ||
      !reader.ReadU8(format_raw) || !reader.ReadU32(desc.data_bytes) ||
      !reader.ReadU64(desc.generation)) {
    return false;
  }

  if (desc.width <= 0 || desc.height <= 0 || desc.channels <= 0 ||
      desc.width > kMaxImageDim || desc.height > kMaxImageDim ||
      desc.channels > kMaxImageChannels) {
    return false;
  }
  if (format_raw > static_cast<uint8_t>(PixelFormat::kRawNchwFp32)) {
    return false;
  }
  if (desc.data_bytes == 0U ||
      static_cast<size_t>(desc.data_bytes) > kMaxFrameBodySize) {
    return false;
  }
  if (reader.Remaining() != 0U) {
    return false;
  }

  desc.format = static_cast<PixelFormat>(format_raw);
  *out_desc = desc;
  return true;
}

FrameDecoder::FrameDecoder(size_t max_body_size)
    : max_body_size_(max_body_size) {}

void FrameDecoder::Reset() {
  buffer_.clear();
  read_offset_ = 0;
  crc_errors_ = 0;
  oversize_errors_ = 0;
  version_errors_ = 0;
  resync_count_ = 0;
}

void FrameDecoder::CompactIfNeeded() {
  if (read_offset_ == 0) {
    return;
  }
  if (read_offset_ >= buffer_.size()) {
    buffer_.clear();
    read_offset_ = 0;
    return;
  }

  constexpr size_t kMinCompactThreshold = 4096;
  if (read_offset_ >= kMinCompactThreshold &&
      read_offset_ * 2 >= buffer_.size()) {
    const size_t remaining = buffer_.size() - read_offset_;
    std::memmove(buffer_.data(), buffer_.data() + read_offset_, remaining);
    buffer_.resize(remaining);
    read_offset_ = 0;
  }
}

size_t FrameDecoder::Feed(const uint8_t* data, size_t len,
                          std::vector<Frame>& out_frames) {
  if (data != nullptr && len > 0) {
    buffer_.insert(buffer_.end(), data, data + len);
  }

  size_t decoded_count = 0;

  while (buffered_bytes() >= 2) {
    const uint8_t* cur = buffer_.data() + read_offset_;
    const size_t avail = buffered_bytes();

    // Verify 2-byte little-endian magic; resync if misaligned.
    if (ReadU16Le(cur) != kFrameMagic) {
      ++resync_count_;
      bool found = false;
      for (size_t i = 1; i + 1 < avail; ++i) {
        if (cur[i] == kMagicLo && cur[i + 1] == kMagicHi) {
          read_offset_ += i;
          found = true;
          break;
        }
      }
      if (!found) {
        // Keep the trailing byte if it could be the first byte of magic.
        if (cur[avail - 1] == kMagicLo) {
          read_offset_ = buffer_.size() - 1;
        } else {
          read_offset_ = buffer_.size();
        }
        CompactIfNeeded();
        break;
      }
      CompactIfNeeded();
      continue;
    }

    // Need full header before parsing metadata.
    if (avail < kFrameHeaderSize) {
      break;
    }

    const uint8_t version = cur[2];
    if (version != kProtoVersion) {
      ++version_errors_;
      ++read_offset_;
      CompactIfNeeded();
      continue;
    }

    const uint8_t msg_type_raw = cur[3];
    const uint32_t seq_id = ReadU32Le(cur + 4);
    const uint32_t body_len = ReadU32Le(cur + 8);

    if (static_cast<size_t>(body_len) > max_body_size_ ||
        static_cast<size_t>(body_len) >
            std::numeric_limits<size_t>::max() - kFrameHeaderSize -
                kFrameTrailerSize) {
      ++oversize_errors_;
      ++read_offset_;
      CompactIfNeeded();
      continue;
    }

    const size_t total_frame_size =
        kFrameHeaderSize + static_cast<size_t>(body_len) + kFrameTrailerSize;
    if (avail < total_frame_size) {
      break;
    }

    const uint32_t expected_crc =
        ReadU32Le(cur + kFrameHeaderSize + static_cast<size_t>(body_len));
    const uint32_t actual_crc =
        ComputeCrc32(cur, kFrameHeaderSize + static_cast<size_t>(body_len));
    if (actual_crc != expected_crc) {
      ++crc_errors_;
      ++read_offset_;
      CompactIfNeeded();
      continue;
    }

    Frame frame;
    frame.type = static_cast<MsgType>(msg_type_raw);
    frame.seq_id = seq_id;
    if (body_len > 0) {
      frame.body.assign(cur + kFrameHeaderSize,
                        cur + kFrameHeaderSize + static_cast<size_t>(body_len));
    }
    out_frames.push_back(std::move(frame));
    ++decoded_count;

    read_offset_ += total_frame_size;
    CompactIfNeeded();
  }

  CompactIfNeeded();
  return decoded_count;
}

}  // namespace edge_infer
