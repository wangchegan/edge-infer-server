#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace edge_infer {

enum class StatusCode : int32_t {
  kOk = 0,
  kInvalidArg = 1,
  kQueueFull = 2,
  kTimeout = 3,
  kBackendError = 4,
  kProtocolError = 5,
  kShuttingDown = 6,
  kNotSupported = 7,
};

inline const char* StatusCodeToString(StatusCode code) {
  switch (code) {
    case StatusCode::kOk:
      return "OK";
    case StatusCode::kInvalidArg:
      return "INVALID_ARG";
    case StatusCode::kQueueFull:
      return "QUEUE_FULL";
    case StatusCode::kTimeout:
      return "TIMEOUT";
    case StatusCode::kBackendError:
      return "BACKEND_ERROR";
    case StatusCode::kProtocolError:
      return "PROTOCOL_ERROR";
    case StatusCode::kShuttingDown:
      return "SHUTTING_DOWN";
    case StatusCode::kNotSupported:
      return "NOT_SUPPORTED";
  }
  return "UNKNOWN";
}

enum class PixelFormat : uint8_t {
  kBgr888 = 0,
  kRgb888 = 1,
  kRawNchwFp32 = 2,
};

struct BufferBlock {
  uint8_t* data = nullptr;
  size_t capacity = 0;
  size_t size = 0;
  bool pinned = false;
};

using PooledBufferPtr = std::shared_ptr<BufferBlock>;

struct Keypoint {
  float x = 0.0f;
  float y = 0.0f;
  float score = 0.0f;
};

struct Detection {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int32_t class_id = 0;
  std::vector<Keypoint> keypoints;
};

struct InferRequest {
  uint64_t seq_id = 0;
  int32_t width = 0;
  int32_t height = 0;
  int32_t channels = 3;
  PixelFormat format = PixelFormat::kBgr888;
  PooledBufferPtr pooled_payload;
  std::vector<uint8_t> owned_payload;
  std::chrono::steady_clock::time_point enqueue_time{};

  const uint8_t* payload_data() const {
    if (pooled_payload && pooled_payload->data != nullptr) {
      return pooled_payload->data;
    }
    return owned_payload.empty() ? nullptr : owned_payload.data();
  }

  size_t payload_size() const {
    if (pooled_payload && pooled_payload->data != nullptr) {
      return pooled_payload->size;
    }
    return owned_payload.size();
  }
};

struct InferResult {
  uint64_t seq_id = 0;
  StatusCode status = StatusCode::kOk;
  std::string error_msg;
  double preproc_ms = 0.0;
  double infer_ms = 0.0;
  double postproc_ms = 0.0;
  double total_ms = 0.0;
  std::vector<Detection> detections;
};

struct LatencyStats {
  uint64_t submitted = 0;
  uint64_t completed = 0;
  uint64_t ok_count = 0;
  uint64_t rejected_count = 0;
  uint64_t dropped_count = 0;
  uint64_t error_count = 0;
  uint64_t pending = 0;
  uint64_t total_batches = 0;
  double avg_batch_size = 0.0;
  double mean_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

}  // namespace edge_infer
