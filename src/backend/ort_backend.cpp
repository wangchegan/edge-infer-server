#include "edge_infer/infer_backend.hpp"

#ifdef EDGE_INFER_ENABLE_ORT

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "edge_infer/logger.hpp"
#include "edge_infer/preprocess.hpp"
#include "edge_infer/yolo_postprocess.hpp"

namespace edge_infer {

namespace {

using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point start, SteadyClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

// Single process-wide Ort::Env avoids ORT thread-pool lifecycle hazards when
// creating and tearing down multiple backend sessions (e.g., benchmarking).
Ort::Env& GetSharedOrtEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "edge_infer_ort");
  return env;
}

#ifdef _WIN32
std::wstring ToOrtModelPath(const std::string& utf8_path) {
  if (utf8_path.empty()) {
    return {};
  }
  const int needed = MultiByteToWideChar(
      CP_UTF8, 0, utf8_path.c_str(), static_cast<int>(utf8_path.size()),
      nullptr, 0);
  if (needed <= 0) {
    return std::wstring(utf8_path.begin(), utf8_path.end());
  }
  std::wstring wide(static_cast<size_t>(needed), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8_path.c_str(),
                      static_cast<int>(utf8_path.size()), wide.data(), needed);
  return wide;
}
#endif

class OrtBackend final : public IInferBackend {
 public:
  OrtBackend()
      : memory_info_(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

  ~OrtBackend() override { Release(); }

  StatusCode Init(const BackendConfig& cfg) override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    ReleaseLocked();

    if (cfg.model_path.empty()) {
      EI_LOG_ERROR("ORT backend Init failed: model_path is empty");
      return StatusCode::kInvalidArg;
    }
    if (!std::filesystem::exists(cfg.model_path)) {
      EI_LOG_ERROR("ORT backend Init failed: model file does not exist: "
                   << cfg.model_path);
      return StatusCode::kInvalidArg;
    }
    if (cfg.input_w <= 0 || cfg.input_h <= 0) {
      EI_LOG_ERROR("ORT backend Init failed: invalid input dimensions "
                   << cfg.input_w << "x" << cfg.input_h);
      return StatusCode::kInvalidArg;
    }

    cfg_ = cfg;
    input_w_ = cfg.input_w;
    input_h_ = cfg.input_h;
    using_cuda_ = false;

    try {
      Ort::SessionOptions session_options;
      session_options.SetIntraOpNumThreads(std::max(1, cfg.intra_threads));
      session_options.SetInterOpNumThreads(1);
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_ENABLE_ALL);

      if (cfg.use_gpu) {
        try {
          OrtCUDAProviderOptions cuda_opts{};
          cuda_opts.device_id = cfg.device_id;
          cuda_opts.gpu_mem_limit = std::numeric_limits<size_t>::max();
          session_options.AppendExecutionProvider_CUDA(cuda_opts);
          using_cuda_ = true;
          EI_LOG_INFO("ORT backend enabled CUDA ExecutionProvider on GPU "
                      << cfg.device_id);
        } catch (const Ort::Exception& ex) {
          using_cuda_ = false;
          EI_LOG_WARN("ORT CUDA ExecutionProvider unavailable ("
                      << ex.what()
                      << "); falling back to CPU ExecutionProvider");
        }
      }

      Ort::Env& env = GetSharedOrtEnv();
#ifdef _WIN32
      const std::wstring model_path_w = ToOrtModelPath(cfg.model_path);
      session_ = std::make_unique<Ort::Session>(env, model_path_w.c_str(),
                                                session_options);
#else
      session_ = std::make_unique<Ort::Session>(env, cfg.model_path.c_str(),
                                                session_options);
#endif

      if (session_->GetInputCount() < 1 || session_->GetOutputCount() < 1) {
        EI_LOG_ERROR("ORT model must have at least 1 input and 1 output");
        ReleaseLocked();
        return StatusCode::kBackendError;
      }

      Ort::AllocatorWithDefaultOptions allocator;
      {
        Ort::AllocatedStringPtr in_name =
            session_->GetInputNameAllocated(0, allocator);
        input_name_ = in_name.get();
      }
      {
        Ort::AllocatedStringPtr out_name =
            session_->GetOutputNameAllocated(0, allocator);
        output_name_ = out_name.get();
      }

      // Inspect input tensor type/shape and honor fixed spatial dims if static.
      const auto in_type_info = session_->GetInputTypeInfo(0);
      if (in_type_info.GetONNXType() != ONNX_TYPE_TENSOR) {
        EI_LOG_ERROR("ORT backend requires tensor input");
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      const auto in_tensor_info = in_type_info.GetTensorTypeAndShapeInfo();
      if (in_tensor_info.GetElementType() !=
          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        EI_LOG_ERROR("ORT backend requires FP32 input tensor");
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      const auto in_shape = in_tensor_info.GetShape();
      if (in_shape.size() != 4) {
        EI_LOG_ERROR("ORT backend requires 4D NCHW input tensor, got rank "
                     << in_shape.size());
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      if (in_shape[0] != -1 && in_shape[0] != 1) {
        EI_LOG_ERROR(
            "ORT backend requires input batch dim 1 or dynamic (-1), got N="
            << in_shape[0]);
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      if (in_shape[1] != -1 && in_shape[1] != 3) {
        EI_LOG_ERROR(
            "ORT backend expects 3-channel NCHW input (or dynamic -1), got C="
            << in_shape[1]);
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      if (in_shape[2] == 0 || in_shape[3] == 0) {
        EI_LOG_ERROR("ORT model has zero spatial input dimension: "
                     << in_shape[3] << "x" << in_shape[2]);
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
      const int target_h =
          (in_shape[2] > 0) ? static_cast<int>(in_shape[2]) : input_h_;
      const int target_w =
          (in_shape[3] > 0) ? static_cast<int>(in_shape[3]) : input_w_;
      if (target_h != input_h_ || target_w != input_w_) {
        EI_LOG_WARN("ORT model has static input shape "
                    << target_w << "x" << target_h
                    << "; overriding configured " << input_w_ << "x"
                    << input_h_);
        input_h_ = target_h;
        input_w_ = target_w;
      }

      const bool dynamic_batch = (in_shape[0] < 0);
      max_supported_batch_ = dynamic_batch ? std::max(1, cfg.max_batch) : 1;
      if (!dynamic_batch && cfg.max_batch > 1) {
        EI_LOG_WARN("ORT model has static batch dim 1; clamping max_batch from "
                    << cfg.max_batch << " to 1");
      }

      const auto out_type_info = session_->GetOutputTypeInfo(0);
      const auto out_tensor_info = out_type_info.GetTensorTypeAndShapeInfo();
      const auto out_shape_hint = out_tensor_info.GetShape();

      single_input_elems_ = static_cast<size_t>(3) *
                            static_cast<size_t>(input_h_) *
                            static_cast<size_t>(input_w_);
      batch_input_buf_.assign(
          static_cast<size_t>(max_supported_batch_) * single_input_elems_,
          0.0f);

      initialized_ = true;
      std::ostringstream out_shape_ss;
      out_shape_ss << "[";
      for (size_t i = 0; i < out_shape_hint.size(); ++i) {
        if (i > 0) out_shape_ss << ",";
        out_shape_ss << out_shape_hint[i];
      }
      out_shape_ss << "]";
      EI_LOG_INFO("ORT backend initialized: model="
                  << cfg.model_path << " ep=" << (using_cuda_ ? "CUDA" : "CPU")
                  << " max_batch=" << max_supported_batch_
                  << " input=" << input_name_ << "["
                  << (dynamic_batch ? -1 : 1) << ",3," << input_h_ << ","
                  << input_w_ << "] output=" << output_name_
                  << out_shape_ss.str());
      return StatusCode::kOk;
    } catch (const Ort::Exception& ex) {
      EI_LOG_ERROR("ORT backend Init exception: " << ex.what());
      ReleaseLocked();
      return StatusCode::kBackendError;
    } catch (const std::exception& ex) {
      EI_LOG_ERROR("ORT backend Init std::exception: " << ex.what());
      ReleaseLocked();
      return StatusCode::kBackendError;
    }
  }

  StatusCode Warmup(int iters) override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    if (!initialized_ || !session_) {
      return StatusCode::kBackendError;
    }
    if (iters <= 0) {
      return StatusCode::kOk;
    }

    std::fill_n(batch_input_buf_.begin(), single_input_elems_, 0.0f);
    const std::array<int64_t, 4> input_shape = {
        1, 3, static_cast<int64_t>(input_h_), static_cast<int64_t>(input_w_)};
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    try {
      for (int i = 0; i < iters; ++i) {
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, batch_input_buf_.data(), single_input_elems_,
            input_shape.data(), input_shape.size());
        auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names,
                                     &input_tensor, 1, output_names, 1);
        (void)outputs;
      }
      return StatusCode::kOk;
    } catch (const Ort::Exception& ex) {
      EI_LOG_ERROR("ORT backend Warmup failed: " << ex.what());
      return StatusCode::kBackendError;
    }
  }

  StatusCode Infer(const InferRequest& req, InferResult& res) override {
    std::vector<const InferRequest*> reqs{&req};
    std::vector<InferResult> results;
    const StatusCode rc = InferBatch(reqs, results);
    if (!results.empty()) {
      res = std::move(results[0]);
    } else {
      res = InferResult{};
      res.seq_id = req.seq_id;
      res.status = rc;
    }
    return res.status;
  }

  StatusCode InferBatch(const std::vector<const InferRequest*>& reqs,
                        std::vector<InferResult>& results) override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    results.assign(reqs.size(), InferResult{});
    if (reqs.empty()) {
      return StatusCode::kOk;
    }

    if (!initialized_ || !session_) {
      for (size_t i = 0; i < reqs.size(); ++i) {
        if (reqs[i] != nullptr) {
          results[i].seq_id = reqs[i]->seq_id;
        }
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "ORT backend not initialized";
      }
      return StatusCode::kBackendError;
    }

    const size_t single_input_bytes = single_input_elems_ * sizeof(float);
    StatusCode overall = StatusCode::kOk;
    std::vector<size_t> valid_indices;
    valid_indices.reserve(reqs.size());

    for (size_t i = 0; i < reqs.size(); ++i) {
      const InferRequest* req_ptr = reqs[i];
      if (req_ptr == nullptr) {
        results[i].status = StatusCode::kInvalidArg;
        results[i].error_msg = "Null request pointer in batch";
        if (overall == StatusCode::kOk) overall = StatusCode::kInvalidArg;
        continue;
      }
      const InferRequest& req = *req_ptr;
      results[i].seq_id = req.seq_id;

      const uint8_t* payload = req.payload_data();
      const size_t payload_bytes = req.payload_size();
      if (payload == nullptr || payload_bytes == 0) {
        results[i].status = StatusCode::kInvalidArg;
        results[i].error_msg = "empty inference payload";
        if (overall == StatusCode::kOk) overall = StatusCode::kInvalidArg;
        continue;
      }

      if (req.format == PixelFormat::kBgr888 ||
          req.format == PixelFormat::kRgb888) {
        if (req.width <= 0 || req.height <= 0) {
          results[i].status = StatusCode::kInvalidArg;
          results[i].error_msg = "invalid image dimensions";
          if (overall == StatusCode::kOk) overall = StatusCode::kInvalidArg;
          continue;
        }
        const uint64_t pixels = static_cast<uint64_t>(req.width) *
                                static_cast<uint64_t>(req.height);
        if (pixels > std::numeric_limits<size_t>::max() / 3U ||
            payload_bytes < static_cast<size_t>(pixels * 3ULL)) {
          results[i].status = StatusCode::kInvalidArg;
          results[i].error_msg = "payload smaller than W*H*3";
          if (overall == StatusCode::kOk) overall = StatusCode::kInvalidArg;
          continue;
        }
      } else if (req.format == PixelFormat::kRawNchwFp32) {
        if (payload_bytes < single_input_bytes) {
          results[i].status = StatusCode::kInvalidArg;
          results[i].error_msg =
              "raw NCHW FP32 payload smaller than expected tensor";
          if (overall == StatusCode::kOk) overall = StatusCode::kInvalidArg;
          continue;
        }
      } else {
        results[i].status = StatusCode::kNotSupported;
        results[i].error_msg = "unsupported pixel format";
        if (overall == StatusCode::kOk) overall = StatusCode::kNotSupported;
        continue;
      }

      valid_indices.push_back(i);
    }

    const int max_b = std::max(1, max_supported_batch_);
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};

    for (size_t offset = 0; offset < valid_indices.size();
         offset += static_cast<size_t>(max_b)) {
      const int chunk_b = static_cast<int>(
          std::min(static_cast<size_t>(max_b), valid_indices.size() - offset));

      auto fail_chunk = [&](StatusCode code, const std::string& msg) {
        for (int b = 0; b < chunk_b; ++b) {
          InferResult& r = results[valid_indices[offset + static_cast<size_t>(b)]];
          r.status = code;
          r.error_msg = msg;
        }
        if (overall == StatusCode::kOk) {
          overall = code;
        }
      };

      const size_t batch_elems =
          static_cast<size_t>(chunk_b) * single_input_elems_;
      if (batch_input_buf_.size() < batch_elems) {
        batch_input_buf_.resize(batch_elems);
      }

      const auto t_total_start = SteadyClock::now();

      // 1. Preprocess all B requests contiguously into batch_input_buf_.
      std::vector<LetterBoxInfo> lbs(static_cast<size_t>(chunk_b));
      for (int b = 0; b < chunk_b; ++b) {
        const InferRequest& req =
            *reqs[valid_indices[offset + static_cast<size_t>(b)]];
        float* dst = batch_input_buf_.data() +
                     static_cast<size_t>(b) * single_input_elems_;
        if (req.format == PixelFormat::kBgr888 ||
            req.format == PixelFormat::kRgb888) {
          const bool bgr_to_rgb = (req.format == PixelFormat::kBgr888);
          lbs[static_cast<size_t>(b)] = LetterBoxPreprocessCpu(
              req.payload_data(), req.width, req.height, dst, input_w_,
              input_h_, bgr_to_rgb);
        } else {
          std::memcpy(dst, req.payload_data(), single_input_bytes);
          LetterBoxInfo& lb = lbs[static_cast<size_t>(b)];
          lb.scale = 1.0f;
          lb.pad_x = 0;
          lb.pad_y = 0;
          lb.src_w = (req.width > 0) ? req.width : input_w_;
          lb.src_h = (req.height > 0) ? req.height : input_h_;
          lb.dst_w = input_w_;
          lb.dst_h = input_h_;
        }
      }
      const auto t_pre_end = SteadyClock::now();
      const double chunk_preproc_ms = ElapsedMs(t_total_start, t_pre_end);

      // 2. Batched ONNX Runtime Inference.
      const std::array<int64_t, 4> input_shape = {
          static_cast<int64_t>(chunk_b), 3, static_cast<int64_t>(input_h_),
          static_cast<int64_t>(input_w_)};

      std::vector<Ort::Value> output_tensors;
      try {
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, batch_input_buf_.data(), batch_elems,
            input_shape.data(), input_shape.size());
        output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names,
                                       &input_tensor, 1, output_names, 1);
      } catch (const Ort::Exception& ex) {
        const std::string msg = std::string("ORT Run failed: ") + ex.what();
        EI_LOG_ERROR(msg);
        fail_chunk(StatusCode::kBackendError, msg);
        continue;
      }
      const auto t_infer_end = SteadyClock::now();
      const double chunk_infer_ms = ElapsedMs(t_pre_end, t_infer_end);

      if (output_tensors.empty() || !output_tensors[0].IsTensor()) {
        fail_chunk(StatusCode::kBackendError,
                   "ORT returned empty or non-tensor output");
        continue;
      }

      // 3. YOLOv8 Postprocessing across batch slices.
      const auto out_info = output_tensors[0].GetTensorTypeAndShapeInfo();
      if (out_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        fail_chunk(StatusCode::kBackendError,
                   "ORT output tensor is not FP32");
        continue;
      }
      const auto out_shape = out_info.GetShape();
      if (out_shape.size() != 3) {
        fail_chunk(StatusCode::kBackendError,
                   "unexpected ORT output tensor rank (expected 3D [B,C,N])");
        continue;
      }
      if (out_shape[0] != static_cast<int64_t>(chunk_b)) {
        fail_chunk(StatusCode::kBackendError,
                   "ORT output batch size mismatch");
        continue;
      }
      if (out_shape[1] <= 0 || out_shape[2] <= 0 ||
          out_shape[1] > std::numeric_limits<int>::max() ||
          out_shape[2] > std::numeric_limits<int>::max()) {
        fail_chunk(StatusCode::kBackendError,
                   "invalid ORT output tensor dimensions");
        continue;
      }

      const int dim1 = static_cast<int>(out_shape[1]);
      const int dim2 = static_cast<int>(out_shape[2]);
      const size_t single_out_elems =
          static_cast<size_t>(dim1) * static_cast<size_t>(dim2);
      if (out_info.GetElementCount() <
          static_cast<size_t>(chunk_b) * single_out_elems) {
        fail_chunk(StatusCode::kBackendError,
                   "ORT output tensor element count smaller than shape");
        continue;
      }

      YoloPostConfig post_cfg = cfg_.post_cfg;
      const int expected_channels =
          4 + post_cfg.num_classes + 3 * post_cfg.num_keypoints;
      if (dim1 == expected_channels && dim2 != expected_channels) {
        post_cfg.channels_first = true;
      } else if (dim2 == expected_channels && dim1 != expected_channels) {
        post_cfg.channels_first = false;
      }

      const int num_channels = post_cfg.channels_first ? dim1 : dim2;
      const int num_anchors = post_cfg.channels_first ? dim2 : dim1;
      const float* out_data = output_tensors[0].GetTensorData<float>();
      if (out_data == nullptr) {
        fail_chunk(StatusCode::kBackendError,
                   "ORT returned null output tensor data");
        continue;
      }

      for (int b = 0; b < chunk_b; ++b) {
        InferResult& r = results[valid_indices[offset + static_cast<size_t>(b)]];
        r.detections = DecodeYoloV8Output(
            out_data + static_cast<size_t>(b) * single_out_elems, num_channels,
            num_anchors, lbs[static_cast<size_t>(b)], post_cfg);
      }

      const auto t_post_end = SteadyClock::now();
      const double chunk_postproc_ms = ElapsedMs(t_infer_end, t_post_end);
      const double chunk_total_ms = ElapsedMs(t_total_start, t_post_end);

      for (int b = 0; b < chunk_b; ++b) {
        InferResult& r = results[valid_indices[offset + static_cast<size_t>(b)]];
        r.preproc_ms = chunk_preproc_ms;
        r.infer_ms = chunk_infer_ms;
        r.postproc_ms = chunk_postproc_ms;
        r.total_ms = chunk_total_ms;
        r.status = StatusCode::kOk;
      }
    }

    return overall;
  }

  int MaxSupportedBatch() const override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    return max_supported_batch_;
  }

  std::string Name() const override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    return std::string("onnxruntime(") + (using_cuda_ ? "cuda" : "cpu") + ")";
  }

  void Release() override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    ReleaseLocked();
  }

 private:
  void ReleaseLocked() {
    session_.reset();
    batch_input_buf_.clear();
    batch_input_buf_.shrink_to_fit();
    input_name_.clear();
    output_name_.clear();
    single_input_elems_ = 0;
    max_supported_batch_ = 1;
    using_cuda_ = false;
    initialized_ = false;
  }

  BackendConfig cfg_{};
  Ort::MemoryInfo memory_info_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
  std::vector<float> batch_input_buf_;
  size_t single_input_elems_ = 0;
  int input_w_ = 640;
  int input_h_ = 640;
  int max_supported_batch_ = 1;
  bool using_cuda_ = false;
  bool initialized_ = false;
  mutable std::mutex infer_mu_;
};

}  // namespace

std::unique_ptr<IInferBackend> CreateOrtBackend();

std::unique_ptr<IInferBackend> CreateOrtBackend() {
  return std::make_unique<OrtBackend>();
}

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_ORT
