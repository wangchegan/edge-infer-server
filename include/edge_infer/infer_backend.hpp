#pragma once

#include <memory>
#include <string>
#include <vector>

#include "edge_infer/types.hpp"
#include "edge_infer/yolo_postprocess.hpp"

namespace edge_infer {

enum class BackendType : uint8_t {
  kMock = 0,
  kOnnxRuntime = 1,
  kTensorRT = 2,
};

enum class PrecisionMode : uint8_t {
  kFp32 = 0,
  kFp16 = 1,
  kInt8 = 2,
};

struct BackendConfig {
  BackendType type = BackendType::kMock;
  std::string model_path;         // .onnx or .engine
  std::string engine_cache_path;  // serialized TensorRT .engine path
  std::string calib_dir;          // image dir for INT8 PTQ calibration
  std::string calib_cache_path;   // TensorRT INT8 calibration table cache
  PrecisionMode precision = PrecisionMode::kFp16;
  int input_w = 640;
  int input_h = 640;
  int max_batch = 1;
  int intra_threads = 4;
  int device_id = 0;
  bool use_gpu = true;
  int mock_latency_us = 1500;
  bool mock_inject_error = false;
  // Substring patterns for TensorRT sensitive layers forced to FP16 when
  // precision == kInt8 (e.g. {"/model.22", "/model.0"} for YOLOv8).
  std::vector<std::string> fp16_fallback_patterns;
  // Use TensorRT IInt8MinMaxCalibrator instead of IInt8EntropyCalibrator2
  // (avoids KL-entropy clipping on sparse long-tail Sigmoid/DFL heads).
  bool int8_use_minmax = false;
  // Use fused CUDA YOLOv8 decode/confidence-filter kernel on GPU (reduces D2H
  // transfer from ~2.8 MB/frame to < 4 KB/frame).
  bool use_cuda_postprocess = true;
  YoloPostConfig post_cfg;
};

class IInferBackend {
 public:
  virtual ~IInferBackend() = default;

  virtual StatusCode Init(const BackendConfig& cfg) = 0;
  virtual StatusCode Warmup(int iters) = 0;
  virtual StatusCode Infer(const InferRequest& req, InferResult& res) = 0;

  // Batched inference entry point for dynamic batching. Backends that support
  // native GPU/CPU batching override this; default falls back to serial Infer.
  virtual StatusCode InferBatch(const std::vector<const InferRequest*>& reqs,
                                std::vector<InferResult>& results) {
    results.resize(reqs.size());
    StatusCode overall = StatusCode::kOk;
    for (size_t i = 0; i < reqs.size(); ++i) {
      if (reqs[i] == nullptr) {
        results[i].status = StatusCode::kInvalidArg;
        results[i].error_msg = "Null request pointer in batch";
        if (overall == StatusCode::kOk) {
          overall = StatusCode::kInvalidArg;
        }
        continue;
      }
      const StatusCode rc = Infer(*reqs[i], results[i]);
      if (rc != StatusCode::kOk && overall == StatusCode::kOk) {
        overall = rc;
      }
    }
    return overall;
  }

  virtual int MaxSupportedBatch() const { return 1; }
  virtual std::string Name() const = 0;
  virtual void Release() = 0;
};

std::unique_ptr<IInferBackend> CreateBackend(BackendType type);
BackendType ParseBackendType(const std::string& name);
PrecisionMode ParsePrecisionMode(const std::string& name);

}  // namespace edge_infer
