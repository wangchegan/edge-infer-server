#include "edge_infer/infer_backend.hpp"

#ifdef EDGE_INFER_ENABLE_TRT

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "edge_infer/logger.hpp"
#include "edge_infer/preprocess.hpp"
#include "edge_infer/yolo_postprocess.hpp"
#include "trt_calibrator.hpp"

namespace edge_infer {

namespace {

using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point start, SteadyClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

const char* PrecisionToString(PrecisionMode mode) {
  switch (mode) {
    case PrecisionMode::kFp32:
      return "fp32";
    case PrecisionMode::kFp16:
      return "fp16";
    case PrecisionMode::kInt8:
      return "int8";
  }
  return "unknown";
}

bool EndsWithIgnoreCase(const std::string& text, const std::string& suffix) {
  if (text.size() < suffix.size()) {
    return false;
  }
  const size_t offset = text.size() - suffix.size();
  for (size_t i = 0; i < suffix.size(); ++i) {
    const unsigned char a = static_cast<unsigned char>(text[offset + i]);
    const unsigned char b = static_cast<unsigned char>(suffix[i]);
    if (std::tolower(a) != std::tolower(b)) {
      return false;
    }
  }
  return true;
}

size_t AlignUp16(size_t bytes) {
  return (bytes + 15U) & ~static_cast<size_t>(15U);
}

bool HasNonEmptyPattern(const std::vector<std::string>& patterns) {
  for (const auto& p : patterns) {
    if (!p.empty()) {
      return true;
    }
  }
  return false;
}

bool CheckCuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    EI_LOG_ERROR("CUDA error during " << what << ": "
                                      << cudaGetErrorString(err));
    return false;
  }
  return true;
}

bool ReadBinaryFile(const std::string& path, std::vector<char>& out) {
  out.clear();
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return false;
  }
  const std::streampos sz = ifs.tellg();
  if (sz <= 0) {
    return false;
  }
  out.resize(static_cast<size_t>(sz));
  ifs.seekg(0, std::ios::beg);
  ifs.read(out.data(), static_cast<std::streamsize>(sz));
  return static_cast<size_t>(ifs.gcount()) == out.size();
}

bool WriteBinaryFile(const std::string& path, const void* data, size_t bytes) {
  if (path.empty() || data == nullptr || bytes == 0) {
    return false;
  }
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
  }
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    return false;
  }
  ofs.write(static_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
  return ofs.good();
}

class TrtLogger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (msg == nullptr) {
      return;
    }
    try {
      switch (severity) {
        case Severity::kINTERNAL_ERROR:
        case Severity::kERROR:
          EI_LOG_ERROR("[TRT] " << msg);
          break;
        case Severity::kWARNING:
          EI_LOG_WARN("[TRT] " << msg);
          break;
        case Severity::kINFO:
          EI_LOG_DEBUG("[TRT] " << msg);
          break;
        case Severity::kVERBOSE:
          break;
      }
    } catch (...) {
      // noexcept contract.
    }
  }
};

class TrtBackend final : public IInferBackend {
 public:
  TrtBackend() = default;
  ~TrtBackend() override { Release(); }

  StatusCode Init(const BackendConfig& cfg) override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    ReleaseLocked();

    if (cfg.model_path.empty()) {
      EI_LOG_ERROR("TensorRT backend Init failed: model_path is empty");
      return StatusCode::kInvalidArg;
    }
    if (cfg.input_w <= 0 || cfg.input_h <= 0) {
      EI_LOG_ERROR("TensorRT backend Init failed: invalid input dims "
                   << cfg.input_w << "x" << cfg.input_h);
      return StatusCode::kInvalidArg;
    }

    if (!CheckCuda(cudaSetDevice(cfg.device_id), "cudaSetDevice(Init)")) {
      return StatusCode::kBackendError;
    }

    cfg_ = cfg;
    input_w_ = cfg.input_w;
    input_h_ = cfg.input_h;

    std::vector<char> serialized_engine;
    const bool model_is_engine =
        EndsWithIgnoreCase(cfg.model_path, ".engine") ||
        EndsWithIgnoreCase(cfg.model_path, ".plan");

    if (model_is_engine) {
      if (!ReadBinaryFile(cfg.model_path, serialized_engine)) {
        EI_LOG_ERROR("Failed to load TensorRT engine file: " << cfg.model_path);
        return StatusCode::kInvalidArg;
      }
      EI_LOG_INFO("Loaded prebuilt TensorRT engine from "
                  << cfg.model_path << " (" << serialized_engine.size()
                  << " bytes)");
    } else if (!cfg.engine_cache_path.empty() &&
               std::filesystem::exists(cfg.engine_cache_path) &&
               ReadBinaryFile(cfg.engine_cache_path, serialized_engine)) {
      EI_LOG_INFO("Loaded cached TensorRT engine from "
                  << cfg.engine_cache_path << " (" << serialized_engine.size()
                  << " bytes)");
    } else {
      if (!std::filesystem::exists(cfg.model_path)) {
        EI_LOG_ERROR("ONNX model file does not exist: " << cfg.model_path);
        return StatusCode::kInvalidArg;
      }
      if (!BuildEngineFromOnnx(cfg, serialized_engine)) {
        ReleaseLocked();
        return StatusCode::kBackendError;
      }
    }

    // Deserialize ICudaEngine & create IExecutionContext.
    runtime_.reset(nvinfer1::createInferRuntime(trt_logger_));
    if (!runtime_) {
      EI_LOG_ERROR("nvinfer1::createInferRuntime returned nullptr");
      ReleaseLocked();
      return StatusCode::kBackendError;
    }

    engine_.reset(runtime_->deserializeCudaEngine(serialized_engine.data(),
                                                  serialized_engine.size()));
    if (!engine_) {
      EI_LOG_ERROR("TensorRT deserializeCudaEngine failed");
      ReleaseLocked();
      return StatusCode::kBackendError;
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
      EI_LOG_ERROR("TensorRT createExecutionContext failed");
      ReleaseLocked();
      return StatusCode::kBackendError;
    }

    if (!InspectBindingsAndShapes()) {
      ReleaseLocked();
      return StatusCode::kBackendError;
    }

    if (!AllocateCudaResources()) {
      ReleaseLocked();
      return StatusCode::kBackendError;
    }

    initialized_ = true;
    EI_LOG_INFO("TensorRT backend initialized: precision="
                << PrecisionToString(cfg_.precision)
                << ((cfg_.precision == PrecisionMode::kInt8 &&
                     HasNonEmptyPattern(cfg_.fp16_fallback_patterns))
                        ? "+fp16"
                        : "")
                << " device=" << cfg_.device_id
                << " max_batch=" << engine_max_batch_
                << " cuda_postproc="
                << (cfg_.use_cuda_postprocess ? "ON" : "OFF")
                << " input=" << input_tensor_name_ << "["
                << (has_dynamic_input_ ? -1 : 1) << ",3," << input_h_ << ","
                << input_w_ << "] output=" << output_tensor_name_ << "[B,"
                << output_dim1_ << "," << output_dim2_ << "]");
    return StatusCode::kOk;
  }

  StatusCode Warmup(int iters) override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    if (!initialized_ || !context_) {
      return StatusCode::kBackendError;
    }
    if (iters <= 0) {
      return StatusCode::kOk;
    }
    if (!CheckCuda(cudaSetDevice(cfg_.device_id), "cudaSetDevice(Warmup)")) {
      return StatusCode::kBackendError;
    }

    const size_t total_input_bytes =
        static_cast<size_t>(engine_max_batch_) * single_input_bytes_;
    if (!CheckCuda(
            cudaMemsetAsync(d_input_, 0, total_input_bytes, infer_stream_),
            "cudaMemsetAsync(Warmup)")) {
      return StatusCode::kBackendError;
    }

    if (engine_max_batch_ > 1) {
      if (!EnqueueInference(engine_max_batch_) ||
          !CheckCuda(cudaStreamSynchronize(infer_stream_),
                     "cudaStreamSynchronize(Warmup max_batch)")) {
        cudaStreamSynchronize(infer_stream_);
        return StatusCode::kBackendError;
      }
    }

    for (int i = 0; i < iters; ++i) {
      if (!EnqueueInference(1)) {
        cudaStreamSynchronize(infer_stream_);
        return StatusCode::kBackendError;
      }
    }

    if (!CheckCuda(cudaStreamSynchronize(infer_stream_),
                   "cudaStreamSynchronize(Warmup)")) {
      return StatusCode::kBackendError;
    }
    return StatusCode::kOk;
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

    if (!initialized_ || !context_) {
      for (size_t i = 0; i < reqs.size(); ++i) {
        if (reqs[i] != nullptr) {
          results[i].seq_id = reqs[i]->seq_id;
        }
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "TensorRT backend not initialized";
      }
      return StatusCode::kBackendError;
    }

    if (!CheckCuda(cudaSetDevice(cfg_.device_id),
                   "cudaSetDevice(InferBatch)")) {
      for (size_t i = 0; i < reqs.size(); ++i) {
        if (reqs[i] != nullptr) {
          results[i].seq_id = reqs[i]->seq_id;
        }
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "cudaSetDevice failed";
      }
      return StatusCode::kBackendError;
    }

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
        if (payload_bytes < single_input_bytes_) {
          results[i].status = StatusCode::kInvalidArg;
          results[i].error_msg =
              "raw NCHW FP32 payload smaller than input tensor";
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

    const int max_b = std::max(1, engine_max_batch_);
    const bool use_cuda_post =
        cfg_.use_cuda_postprocess && resolved_post_cfg_.num_keypoints >= 0 &&
        resolved_post_cfg_.num_keypoints <= kCudaMaxKeypoints &&
        out_channels_ >= 5 && out_anchors_ > 0;

    for (size_t offset = 0; offset < valid_indices.size();
         offset += static_cast<size_t>(max_b)) {
      const int chunk_b = static_cast<int>(
          std::min(static_cast<size_t>(max_b), valid_indices.size() - offset));

      bool stream_enqueued = false;
      auto fail_chunk = [&](StatusCode code, const std::string& msg) {
        if (stream_enqueued) {
          cudaStreamSynchronize(infer_stream_);
        }
        for (int b = 0; b < chunk_b; ++b) {
          InferResult& r =
              results[valid_indices[offset + static_cast<size_t>(b)]];
          r.status = code;
          r.error_msg = msg;
        }
        if (overall == StatusCode::kOk) {
          overall = code;
        }
      };

      // Compute raw staging buffer sizes for this chunk.
      size_t needed_d_raw = 0;
      size_t needed_h_raw = 0;
      std::vector<size_t> d_raw_offsets(static_cast<size_t>(chunk_b), 0);
      std::vector<size_t> raw_copy_bytes(static_cast<size_t>(chunk_b), 0);
      std::vector<size_t> h_raw_offsets(static_cast<size_t>(chunk_b), 0);
      std::vector<bool> needs_h_stage(static_cast<size_t>(chunk_b), false);

      for (int b = 0; b < chunk_b; ++b) {
        const InferRequest& req =
            *reqs[valid_indices[offset + static_cast<size_t>(b)]];
        const bool is_pinned =
            (req.pooled_payload && req.pooled_payload->pinned);
        if (req.format == PixelFormat::kBgr888 ||
            req.format == PixelFormat::kRgb888) {
          const size_t nbytes = static_cast<size_t>(req.width) *
                                static_cast<size_t>(req.height) * 3U;
          raw_copy_bytes[static_cast<size_t>(b)] = nbytes;
          d_raw_offsets[static_cast<size_t>(b)] = needed_d_raw;
          needed_d_raw += AlignUp16(nbytes);
          if (!is_pinned) {
            needs_h_stage[static_cast<size_t>(b)] = true;
            h_raw_offsets[static_cast<size_t>(b)] = needed_h_raw;
            needed_h_raw += AlignUp16(nbytes);
          }
        } else {
          raw_copy_bytes[static_cast<size_t>(b)] = single_input_bytes_;
          if (!is_pinned) {
            needs_h_stage[static_cast<size_t>(b)] = true;
            h_raw_offsets[static_cast<size_t>(b)] = needed_h_raw;
            needed_h_raw += AlignUp16(single_input_bytes_);
          }
        }
      }

      if (!EnsureRawCapacity(needed_d_raw, needed_h_raw)) {
        fail_chunk(StatusCode::kBackendError,
                   "failed to resize TensorRT raw staging buffers");
        continue;
      }

      const auto t_chunk_start = SteadyClock::now();

      // Stage unpinned host inputs into pinned staging buffer for async H2D.
      for (int b = 0; b < chunk_b; ++b) {
        if (needs_h_stage[static_cast<size_t>(b)]) {
          const InferRequest& req =
              *reqs[valid_indices[offset + static_cast<size_t>(b)]];
          std::memcpy(h_raw_pinned_ + h_raw_offsets[static_cast<size_t>(b)],
                      req.payload_data(),
                      raw_copy_bytes[static_cast<size_t>(b)]);
        }
      }

      // 1. Async H2D + Fused GPU LetterBox Preprocess for all B images.
      if (!CheckCuda(cudaEventRecord(ev_pre_start_, infer_stream_),
                     "cudaEventRecord(ev_pre_start)")) {
        fail_chunk(StatusCode::kBackendError,
                   "CUDA preproc start event record failed");
        continue;
      }
      stream_enqueued = true;

      bool preproc_ok = true;
      for (int b = 0; b < chunk_b; ++b) {
        const InferRequest& req =
            *reqs[valid_indices[offset + static_cast<size_t>(b)]];
        const uint8_t* pinned_src =
            needs_h_stage[static_cast<size_t>(b)]
                ? (h_raw_pinned_ + h_raw_offsets[static_cast<size_t>(b)])
                : req.payload_data();
        float* d_dst =
            d_input_ + static_cast<size_t>(b) * single_input_elems_;

        if (req.format == PixelFormat::kBgr888 ||
            req.format == PixelFormat::kRgb888) {
          uint8_t* d_raw =
              d_raw_inputs_ + d_raw_offsets[static_cast<size_t>(b)];
          if (!CheckCuda(cudaMemcpyAsync(
                             d_raw, pinned_src,
                             raw_copy_bytes[static_cast<size_t>(b)],
                             cudaMemcpyHostToDevice, infer_stream_),
                         "cudaMemcpyAsync(H2D raw)")) {
            fail_chunk(StatusCode::kBackendError, "CUDA H2D copy failed");
            preproc_ok = false;
            break;
          }

          const bool bgr_to_rgb = (req.format == PixelFormat::kBgr888);
          bool cuda_ok = false;
          h_lb_infos_pinned_[b] = LaunchLetterBoxPreprocessCuda(
              d_raw, req.width, req.height, d_dst, input_w_, input_h_,
              static_cast<void*>(infer_stream_), bgr_to_rgb, 114, &cuda_ok);
          if (!cuda_ok) {
            fail_chunk(StatusCode::kBackendError,
                       "CUDA LetterBox preprocess kernel launch failed");
            preproc_ok = false;
            break;
          }
        } else {
          if (!CheckCuda(cudaMemcpyAsync(d_dst, pinned_src, single_input_bytes_,
                                         cudaMemcpyHostToDevice, infer_stream_),
                         "cudaMemcpyAsync(H2D raw fp32)")) {
            fail_chunk(StatusCode::kBackendError,
                       "CUDA H2D copy for raw FP32 input failed");
            preproc_ok = false;
            break;
          }
          LetterBoxInfo& lb = h_lb_infos_pinned_[b];
          lb.scale = 1.0f;
          lb.pad_x = 0;
          lb.pad_y = 0;
          lb.src_w = (req.width > 0) ? req.width : input_w_;
          lb.src_h = (req.height > 0) ? req.height : input_h_;
          lb.dst_w = input_w_;
          lb.dst_h = input_h_;
        }
      }
      if (!preproc_ok) {
        continue;
      }

      if (!CheckCuda(cudaEventRecord(ev_pre_end_, infer_stream_),
                     "cudaEventRecord(ev_pre_end)") ||
          !CheckCuda(cudaEventRecord(ev_inf_start_, infer_stream_),
                     "cudaEventRecord(ev_inf_start)")) {
        fail_chunk(StatusCode::kBackendError,
                   "CUDA infer start event record failed");
        continue;
      }

      // 2. Batched TensorRT inference.
      if (!EnqueueInference(chunk_b)) {
        fail_chunk(StatusCode::kBackendError, "TensorRT enqueue failed");
        continue;
      }

      if (!CheckCuda(cudaEventRecord(ev_inf_end_, infer_stream_),
                     "cudaEventRecord(ev_inf_end)")) {
        fail_chunk(StatusCode::kBackendError,
                   "CUDA infer end event record failed");
        continue;
      }

      // 3. Postprocessing: Fused CUDA decode+filter or CPU fallback.
      double cpu_post_ms = 0.0;
      if (use_cuda_post) {
        if (!CheckCuda(
                cudaMemcpyAsync(
                    d_lb_infos_, h_lb_infos_pinned_,
                    static_cast<size_t>(chunk_b) * sizeof(LetterBoxInfo),
                    cudaMemcpyHostToDevice, infer_stream_),
                "cudaMemcpyAsync(H2D lb_infos)")) {
          fail_chunk(StatusCode::kBackendError,
                     "CUDA H2D copy for LetterBoxInfo failed");
          continue;
        }

        if (!LaunchYoloV8DecodeFilterCuda(
                d_output_, chunk_b, out_channels_, out_anchors_, d_lb_infos_,
                resolved_post_cfg_, d_cuda_candidates_, d_cuda_counts_,
                kCudaMaxCandidates, static_cast<void*>(infer_stream_))) {
          fail_chunk(StatusCode::kBackendError,
                     "CUDA YOLOv8 decode/filter kernel launch failed");
          continue;
        }

        if (!CheckCuda(cudaMemcpyAsync(
                           h_cuda_counts_, d_cuda_counts_,
                           static_cast<size_t>(chunk_b) * sizeof(int32_t),
                           cudaMemcpyDeviceToHost, infer_stream_),
                       "cudaMemcpyAsync(D2H cuda_counts)") ||
            !CheckCuda(cudaEventRecord(ev_post_gpu_end_, infer_stream_),
                       "cudaEventRecord(ev_post_gpu_end)") ||
            !CheckCuda(cudaStreamSynchronize(infer_stream_),
                       "cudaStreamSynchronize(cuda_counts)")) {
          fail_chunk(StatusCode::kBackendError,
                     "CUDA postprocess count synchronization failed");
          continue;
        }

        const auto t_post_cpu_start = SteadyClock::now();

        bool any_candidates = false;
        bool d2h_cand_ok = true;
        std::vector<int> counts(static_cast<size_t>(chunk_b), 0);
        for (int b = 0; b < chunk_b; ++b) {
          const int raw_cnt = static_cast<int>(h_cuda_counts_[b]);
          if (raw_cnt > kCudaMaxCandidates) {
            EI_LOG_WARN("CUDA postprocess candidate overflow for batch item "
                        << b << ": " << raw_cnt << " > " << kCudaMaxCandidates
                        << " (truncating)");
          }
          const int cnt = std::max(0, std::min(raw_cnt, kCudaMaxCandidates));
          counts[static_cast<size_t>(b)] = cnt;
          if (cnt > 0) {
            const size_t slot_offset = static_cast<size_t>(b) *
                                       static_cast<size_t>(kCudaMaxCandidates);
            if (!CheckCuda(
                    cudaMemcpyAsync(
                        h_cuda_candidates_ + slot_offset,
                        d_cuda_candidates_ + slot_offset,
                        static_cast<size_t>(cnt) * sizeof(CudaRawDetection),
                        cudaMemcpyDeviceToHost, infer_stream_),
                    "cudaMemcpyAsync(D2H cuda_candidates)")) {
              fail_chunk(StatusCode::kBackendError,
                         "CUDA D2H copy for filtered candidates failed");
              d2h_cand_ok = false;
              break;
            }
            any_candidates = true;
          }
        }
        if (!d2h_cand_ok) {
          continue;
        }

        if (any_candidates) {
          if (!CheckCuda(cudaStreamSynchronize(infer_stream_),
                         "cudaStreamSynchronize(cuda_candidates)")) {
            fail_chunk(StatusCode::kBackendError,
                       "CUDA candidate synchronization failed");
            continue;
          }
        }

        for (int b = 0; b < chunk_b; ++b) {
          InferResult& r =
              results[valid_indices[offset + static_cast<size_t>(b)]];
          const int cnt = counts[static_cast<size_t>(b)];
          if (cnt > 0) {
            const size_t slot_offset = static_cast<size_t>(b) *
                                       static_cast<size_t>(kCudaMaxCandidates);
            r.detections = DecodeFromCudaCandidates(
                h_cuda_candidates_ + slot_offset, cnt, resolved_post_cfg_);
          } else {
            r.detections.clear();
          }
        }
        cpu_post_ms = ElapsedMs(t_post_cpu_start, SteadyClock::now());
      } else {
        const size_t batch_out_bytes =
            static_cast<size_t>(chunk_b) * single_output_bytes_;
        if (!CheckCuda(cudaMemcpyAsync(h_output_, d_output_, batch_out_bytes,
                                       cudaMemcpyDeviceToHost, infer_stream_),
                       "cudaMemcpyAsync(D2H output)") ||
            !CheckCuda(cudaEventRecord(ev_post_gpu_end_, infer_stream_),
                       "cudaEventRecord(ev_post_gpu_end)") ||
            !CheckCuda(cudaStreamSynchronize(infer_stream_),
                       "cudaStreamSynchronize(output)")) {
          fail_chunk(StatusCode::kBackendError,
                     "CUDA D2H output copy or synchronization failed");
          continue;
        }

        const auto t_post_cpu_start = SteadyClock::now();
        for (int b = 0; b < chunk_b; ++b) {
          InferResult& r =
              results[valid_indices[offset + static_cast<size_t>(b)]];
          r.detections = DecodeYoloV8Output(
              h_output_ + static_cast<size_t>(b) * single_output_elems_,
              out_channels_, out_anchors_, h_lb_infos_pinned_[b],
              resolved_post_cfg_);
        }
        cpu_post_ms = ElapsedMs(t_post_cpu_start, SteadyClock::now());
      }

      const auto t_chunk_end = SteadyClock::now();

      float gpu_preproc_ms = 0.0f;
      float gpu_infer_ms = 0.0f;
      float gpu_post_ms = 0.0f;
      if (cudaEventElapsedTime(&gpu_preproc_ms, ev_pre_start_, ev_pre_end_) !=
          cudaSuccess) {
        gpu_preproc_ms = 0.0f;
      }
      if (cudaEventElapsedTime(&gpu_infer_ms, ev_inf_start_, ev_inf_end_) !=
          cudaSuccess) {
        gpu_infer_ms = 0.0f;
      }
      if (cudaEventElapsedTime(&gpu_post_ms, ev_inf_end_, ev_post_gpu_end_) !=
          cudaSuccess) {
        gpu_post_ms = 0.0f;
      }

      const double chunk_preproc_ms = static_cast<double>(gpu_preproc_ms);
      const double chunk_infer_ms = static_cast<double>(gpu_infer_ms);
      const double chunk_postproc_ms =
          static_cast<double>(gpu_post_ms) + cpu_post_ms;
      const double chunk_total_ms = ElapsedMs(t_chunk_start, t_chunk_end);

      for (int b = 0; b < chunk_b; ++b) {
        InferResult& r =
            results[valid_indices[offset + static_cast<size_t>(b)]];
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
    return engine_max_batch_;
  }

  std::string Name() const override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    if (cfg_.precision == PrecisionMode::kInt8 &&
        HasNonEmptyPattern(cfg_.fp16_fallback_patterns)) {
      return "tensorrt(int8+fp16)";
    }
    return std::string("tensorrt(") + PrecisionToString(cfg_.precision) + ")";
  }

  void Release() override {
    std::lock_guard<std::mutex> lock(infer_mu_);
    ReleaseLocked();
  }

 private:
  bool BuildEngineFromOnnx(const BackendConfig& cfg,
                           std::vector<char>& serialized_engine) {
    EI_LOG_INFO("Building TensorRT engine from ONNX: "
                << cfg.model_path
                << " precision=" << PrecisionToString(cfg.precision));

    std::unique_ptr<nvinfer1::IBuilder> builder(
        nvinfer1::createInferBuilder(trt_logger_));
    if (!builder) {
      EI_LOG_ERROR("nvinfer1::createInferBuilder returned nullptr");
      return false;
    }

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(0U));
#else
    const uint32_t explicit_batch =
        1U << static_cast<uint32_t>(
            nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(
        builder->createNetworkV2(explicit_batch));
#endif
    if (!network) {
      EI_LOG_ERROR("TensorRT createNetworkV2 returned nullptr");
      return false;
    }

    std::unique_ptr<nvonnxparser::IParser> parser(
        nvonnxparser::createParser(*network, trt_logger_));
    if (!parser) {
      EI_LOG_ERROR("nvonnxparser::createParser returned nullptr");
      return false;
    }

    if (!parser->parseFromFile(
            cfg.model_path.c_str(),
            static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
      EI_LOG_ERROR("Failed to parse ONNX model: " << cfg.model_path);
      for (int i = 0; i < parser->getNbErrors(); ++i) {
        const auto* err = parser->getError(i);
        if (err != nullptr) {
          EI_LOG_ERROR("  ONNX parser error[" << i << "]: " << err->desc());
        }
      }
      return false;
    }

    if (network->getNbInputs() != 1 || network->getNbOutputs() != 1) {
      EI_LOG_ERROR("Parsed ONNX network must have exactly 1 input and 1 output"
                   " (got inputs="
                   << network->getNbInputs()
                   << ", outputs=" << network->getNbOutputs() << ")");
      return false;
    }

    nvinfer1::ITensor* input_tensor = network->getInput(0);
    const nvinfer1::Dims in_dims = input_tensor->getDimensions();
    if (in_dims.nbDims != 4) {
      EI_LOG_ERROR("Parsed ONNX network must have 4D NCHW input, got rank "
                   << in_dims.nbDims);
      return false;
    }
    if (in_dims.d[0] >= 0 && in_dims.d[0] != 1) {
      EI_LOG_ERROR("Parsed ONNX network static batch dim must be 1, got "
                   << in_dims.d[0]);
      return false;
    }
    if (in_dims.d[1] >= 0 && in_dims.d[1] != 3) {
      EI_LOG_ERROR("Parsed ONNX network static channel dim must be 3, got "
                   << in_dims.d[1]);
      return false;
    }
    if (in_dims.d[2] == 0 || in_dims.d[3] == 0) {
      EI_LOG_ERROR("Parsed ONNX network has zero spatial input dims: "
                   << in_dims.d[3] << "x" << in_dims.d[2]);
      return false;
    }
    bool has_dynamic_dims = false;
    for (int i = 0; i < in_dims.nbDims; ++i) {
      if (in_dims.d[i] < 0) {
        has_dynamic_dims = true;
      }
    }
    if (in_dims.d[2] > 0 && in_dims.d[3] > 0) {
      if (in_dims.d[2] != input_h_ || in_dims.d[3] != input_w_) {
        EI_LOG_WARN("ONNX static input dims " << in_dims.d[3] << "x"
                                              << in_dims.d[2]
                                              << " differ from configured "
                                              << input_w_ << "x" << input_h_
                                              << "; using ONNX static dims");
        input_h_ = static_cast<int>(in_dims.d[2]);
        input_w_ = static_cast<int>(in_dims.d[3]);
      }
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(
        builder->createBuilderConfig());
    if (!config) {
      EI_LOG_ERROR("TensorRT createBuilderConfig returned nullptr");
      return false;
    }

#if defined(NV_TENSORRT_MAJOR) &&                                            \
    ((NV_TENSORRT_MAJOR > 8) ||                                              \
     (NV_TENSORRT_MAJOR == 8 && defined(NV_TENSORRT_MINOR) &&                \
      NV_TENSORRT_MINOR >= 4))
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                               static_cast<size_t>(1ULL << 30));
#else
    config->setMaxWorkspaceSize(static_cast<size_t>(1ULL << 30));
#endif

    if (has_dynamic_dims) {
      nvinfer1::IOptimizationProfile* profile =
          builder->createOptimizationProfile();
      if (profile == nullptr) {
        EI_LOG_ERROR("TensorRT createOptimizationProfile returned nullptr");
        return false;
      }
      const int max_batch =
          (in_dims.d[0] < 0) ? std::max(1, cfg.max_batch) : 1;
      const int opt_batch =
          std::min(max_batch, std::max(1, (max_batch + 1) / 2));
      const nvinfer1::Dims4 min_dims{1, 3, input_h_, input_w_};
      const nvinfer1::Dims4 opt_dims{opt_batch, 3, input_h_, input_w_};
      const nvinfer1::Dims4 max_dims{max_batch, 3, input_h_, input_w_};
      if (!profile->setDimensions(input_tensor->getName(),
                                  nvinfer1::OptProfileSelector::kMIN,
                                  min_dims) ||
          !profile->setDimensions(input_tensor->getName(),
                                  nvinfer1::OptProfileSelector::kOPT,
                                  opt_dims) ||
          !profile->setDimensions(input_tensor->getName(),
                                  nvinfer1::OptProfileSelector::kMAX,
                                  max_dims) ||
          config->addOptimizationProfile(profile) < 0) {
        EI_LOG_ERROR("TensorRT execution optimization profile setup failed");
        return false;
      }
    }

    // Keep calibrator alive until buildSerializedNetwork completes.
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#endif
    std::unique_ptr<nvinfer1::IInt8Calibrator> calibrator;
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

    if (cfg.precision == PrecisionMode::kFp16) {
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR < 10)
      if (builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
      } else {
        EI_LOG_WARN("GPU does not report fast FP16; building FP32 engine");
      }
#else
      config->setFlag(nvinfer1::BuilderFlag::kFP16);
#endif
    } else if (cfg.precision == PrecisionMode::kInt8) {
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#endif

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR < 10)
      if (!builder->platformHasFastInt8()) {
        EI_LOG_ERROR("GPU does not support fast INT8 execution");
        return false;
      }
      config->setFlag(nvinfer1::BuilderFlag::kINT8);
      if (builder->platformHasFastFp16()) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
      }
#else
      config->setFlag(nvinfer1::BuilderFlag::kINT8);
      config->setFlag(nvinfer1::BuilderFlag::kFP16);
#endif

      bool calib_ok = false;
      if (cfg.int8_use_minmax) {
        auto mm = std::make_unique<Int8MinMaxCalibrator>(
            /*batch_size=*/1, input_w_, input_h_, cfg.calib_dir,
            cfg.calib_cache_path, /*max_calib_images=*/128);
        calib_ok = mm->ok();
        calibrator = std::move(mm);
      } else {
        auto ent = std::make_unique<Int8EntropyCalibrator>(
            /*batch_size=*/1, input_w_, input_h_, cfg.calib_dir,
            cfg.calib_cache_path, /*max_calib_images=*/128);
        calib_ok = ent->ok();
        calibrator = std::move(ent);
      }
      if (!calib_ok) {
        EI_LOG_ERROR("Failed to initialize INT8 calibrator");
        return false;
      }
      EI_LOG_INFO("TensorRT INT8 calibration algorithm: "
                  << (cfg.int8_use_minmax ? "MinMax" : "Entropy2"));
      config->setInt8Calibrator(calibrator.get());
      if (has_dynamic_dims) {
        // Calibration profile must have fixed kMIN == kOPT == kMAX matching
        // the calibrator batch size (1), never reusing a dynamic max_batch > 1
        // execution profile.
        nvinfer1::IOptimizationProfile* calib_profile =
            builder->createOptimizationProfile();
        if (calib_profile == nullptr) {
          EI_LOG_ERROR(
              "TensorRT createOptimizationProfile for INT8 calibration "
              "returned nullptr");
          return false;
        }
        const nvinfer1::Dims4 calib_dims{1, 3, input_h_, input_w_};
        if (!calib_profile->setDimensions(input_tensor->getName(),
                                          nvinfer1::OptProfileSelector::kMIN,
                                          calib_dims) ||
            !calib_profile->setDimensions(input_tensor->getName(),
                                          nvinfer1::OptProfileSelector::kOPT,
                                          calib_dims) ||
            !calib_profile->setDimensions(input_tensor->getName(),
                                          nvinfer1::OptProfileSelector::kMAX,
                                          calib_dims) ||
            !config->setCalibrationProfile(calib_profile)) {
          EI_LOG_ERROR(
              "TensorRT INT8 calibration profile configuration failed");
          return false;
        }
      }

      if (HasNonEmptyPattern(cfg.fp16_fallback_patterns)) {
#if defined(NV_TENSORRT_MAJOR) &&                                            \
    ((NV_TENSORRT_MAJOR > 8) ||                                              \
     (NV_TENSORRT_MAJOR == 8 && defined(NV_TENSORRT_MINOR) &&                \
      NV_TENSORRT_MINOR >= 2))
        config->setFlag(nvinfer1::BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
        config->setProfilingVerbosity(
            nvinfer1::ProfilingVerbosity::kDETAILED);
#endif
        auto is_float_compute_layer = [](nvinfer1::LayerType type) -> bool {
          switch (type) {
            case nvinfer1::LayerType::kCONVOLUTION:
            case nvinfer1::LayerType::kDECONVOLUTION:
            case nvinfer1::LayerType::kMATRIX_MULTIPLY:
            case nvinfer1::LayerType::kELEMENTWISE:
            case nvinfer1::LayerType::kACTIVATION:
            case nvinfer1::LayerType::kSOFTMAX:
            case nvinfer1::LayerType::kREDUCE:
            case nvinfer1::LayerType::kUNARY:
            case nvinfer1::LayerType::kSCALE:
            case nvinfer1::LayerType::kRESIZE:
            case nvinfer1::LayerType::kPOOLING:
            case nvinfer1::LayerType::kCONCATENATION:
#if defined(NV_TENSORRT_MAJOR) &&                                            \
    ((NV_TENSORRT_MAJOR > 8) ||                                              \
     (NV_TENSORRT_MAJOR == 8 && defined(NV_TENSORRT_MINOR) &&                \
      NV_TENSORRT_MINOR >= 6))
            case nvinfer1::LayerType::kNORMALIZATION:
#endif
            case nvinfer1::LayerType::kPLUGIN_V2:
              return true;
            default:
              return false;
          }
        };

        int32_t pinned_layers = 0;
        const int32_t nb_layers = network->getNbLayers();
        for (int32_t i = 0; i < nb_layers; ++i) {
          nvinfer1::ILayer* layer = network->getLayer(i);
          if (layer == nullptr) {
            continue;
          }
          const char* raw_name = layer->getName();
          if (raw_name == nullptr) {
            continue;
          }
          const std::string layer_name(raw_name);
          bool matched = false;
          for (const auto& pat : cfg.fp16_fallback_patterns) {
            if (!pat.empty() && layer_name.find(pat) != std::string::npos) {
              matched = true;
              break;
            }
          }
          if (!matched) {
            continue;
          }
          if (!is_float_compute_layer(layer->getType())) {
            continue;
          }
          if (layer->getNbInputs() <= 0 || layer->getInput(0) == nullptr) {
            continue;
          }
          const nvinfer1::DataType in0_dt = layer->getInput(0)->getType();
          if (in0_dt != nvinfer1::DataType::kFLOAT &&
              in0_dt != nvinfer1::DataType::kHALF) {
            continue;
          }

          // Pin compute precision ONLY (do not force setOutputType on fused
          // Conv+SiLU layers, which causes tactic-selection conflicts in TRT
          // 10). Let TensorRT pick compatible FP16/FP32 output formats.
          layer->setPrecision(nvinfer1::DataType::kHALF);
          ++pinned_layers;
        }

        std::string patterns_joined;
        for (const auto& pat : cfg.fp16_fallback_patterns) {
          if (pat.empty()) {
            continue;
          }
          if (!patterns_joined.empty()) {
            patterns_joined += ",";
          }
          patterns_joined += pat;
        }
        EI_LOG_INFO("INT8 mixed-precision fallback: pinned "
                    << pinned_layers
                    << " sensitive layers to FP16 matching patterns ["
                    << patterns_joined << "]");
      }

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif
    }

    std::unique_ptr<nvinfer1::IHostMemory> plan(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan || plan->data() == nullptr || plan->size() == 0) {
      EI_LOG_ERROR("TensorRT buildSerializedNetwork failed");
      return false;
    }

    serialized_engine.resize(plan->size());
    std::memcpy(serialized_engine.data(), plan->data(), plan->size());

    if (!cfg.engine_cache_path.empty()) {
      if (WriteBinaryFile(cfg.engine_cache_path, serialized_engine.data(),
                          serialized_engine.size())) {
        EI_LOG_INFO("Saved TensorRT engine cache to "
                    << cfg.engine_cache_path << " (" << serialized_engine.size()
                    << " bytes)");
      } else {
        EI_LOG_WARN("Failed to save TensorRT engine cache to "
                    << cfg.engine_cache_path);
      }
    }
    return true;
  }

  bool InspectBindingsAndShapes() {
    input_tensor_name_.clear();
    output_tensor_name_.clear();

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
    const int32_t nb_tensors = engine_->getNbIOTensors();
    if (nb_tensors != 2) {
      EI_LOG_ERROR(
          "TensorRT backend requires exactly 2 I/O tensors (1 input + 1 "
          "output), got "
          << nb_tensors);
      return false;
    }
    int32_t num_inputs = 0;
    int32_t num_outputs = 0;
    for (int32_t i = 0; i < nb_tensors; ++i) {
      const char* name = engine_->getIOTensorName(i);
      if (name == nullptr) {
        EI_LOG_ERROR("TensorRT engine returned null I/O tensor name at index "
                     << i);
        return false;
      }
      const auto io_mode = engine_->getTensorIOMode(name);
      if (io_mode == nvinfer1::TensorIOMode::kINPUT) {
        ++num_inputs;
        input_tensor_name_ = name;
      } else if (io_mode == nvinfer1::TensorIOMode::kOUTPUT) {
        ++num_outputs;
        output_tensor_name_ = name;
      }
    }
    if (num_inputs != 1 || num_outputs != 1 || input_tensor_name_.empty() ||
        output_tensor_name_.empty()) {
      EI_LOG_ERROR(
          "TensorRT engine must have exactly 1 input and 1 output I/O tensor "
          "(got inputs="
          << num_inputs << ", outputs=" << num_outputs << ")");
      return false;
    }

    if (engine_->getTensorDataType(input_tensor_name_.c_str()) !=
            nvinfer1::DataType::kFLOAT ||
        engine_->getTensorDataType(output_tensor_name_.c_str()) !=
            nvinfer1::DataType::kFLOAT) {
      EI_LOG_ERROR("TensorRT backend requires FP32 I/O tensors");
      return false;
    }

    const nvinfer1::Dims in_dims =
        engine_->getTensorShape(input_tensor_name_.c_str());
    if (in_dims.nbDims != 4) {
      EI_LOG_ERROR("TensorRT backend requires 4D NCHW input tensor, got rank "
                   << in_dims.nbDims);
      return false;
    }
    if (in_dims.d[0] >= 0 && in_dims.d[0] != 1) {
      EI_LOG_ERROR(
          "TensorRT backend requires static input batch size 1, got N="
          << in_dims.d[0]);
      return false;
    }
    if (in_dims.d[1] >= 0 && in_dims.d[1] != 3) {
      EI_LOG_ERROR("TensorRT backend requires 3-channel NCHW input, got C="
                   << in_dims.d[1]);
      return false;
    }
    if (in_dims.d[2] == 0 || in_dims.d[3] == 0) {
      EI_LOG_ERROR("TensorRT engine has zero spatial input dimension: "
                   << in_dims.d[3] << "x" << in_dims.d[2]);
      return false;
    }
    if (in_dims.d[2] > 0) {
      input_h_ = static_cast<int>(in_dims.d[2]);
    }
    if (in_dims.d[3] > 0) {
      input_w_ = static_cast<int>(in_dims.d[3]);
    }
    bool dynamic_input = false;
    for (int i = 0; i < in_dims.nbDims; ++i) {
      if (in_dims.d[i] < 0) {
        dynamic_input = true;
      }
    }
    has_dynamic_input_ = dynamic_input;
    engine_max_batch_ = 1;
    if (in_dims.d[0] < 0 && engine_->getNbOptimizationProfiles() > 0) {
      const nvinfer1::Dims max_prof = engine_->getProfileShape(
          input_tensor_name_.c_str(), 0, nvinfer1::OptProfileSelector::kMAX);
      if (max_prof.nbDims >= 1 && max_prof.d[0] > 0) {
        engine_max_batch_ = std::max(1, static_cast<int>(max_prof.d[0]));
      }
    }
    if (dynamic_input) {
      if (!context_->setInputShape(input_tensor_name_.c_str(),
                                   nvinfer1::Dims4{1, 3, input_h_, input_w_})) {
        EI_LOG_ERROR("TensorRT setInputShape failed for "
                     << input_tensor_name_);
        return false;
      }
      current_batch_size_ = 1;
    } else {
      current_batch_size_ = 1;
    }
    const nvinfer1::Dims out_dims =
        context_->getTensorShape(output_tensor_name_.c_str());
#else
    input_binding_idx_ = -1;
    output_binding_idx_ = -1;
    const int32_t nb_bindings = engine_->getNbBindings();
    if (nb_bindings != 2) {
      EI_LOG_ERROR(
          "TensorRT backend requires exactly 2 bindings (1 input + 1 output), "
          "got "
          << nb_bindings);
      return false;
    }
    int32_t num_inputs = 0;
    int32_t num_outputs = 0;
    for (int32_t i = 0; i < nb_bindings; ++i) {
      const char* name = engine_->getBindingName(i);
      if (name == nullptr) {
        EI_LOG_ERROR("TensorRT engine returned null binding name at index "
                     << i);
        return false;
      }
      if (engine_->bindingIsInput(i)) {
        ++num_inputs;
        input_binding_idx_ = i;
        input_tensor_name_ = name;
      } else {
        ++num_outputs;
        output_binding_idx_ = i;
        output_tensor_name_ = name;
      }
    }
    if (num_inputs != 1 || num_outputs != 1 || input_binding_idx_ < 0 ||
        output_binding_idx_ < 0) {
      EI_LOG_ERROR(
          "TensorRT engine must have exactly 1 input and 1 output binding "
          "(got inputs="
          << num_inputs << ", outputs=" << num_outputs << ")");
      return false;
    }

    if (engine_->getBindingDataType(input_binding_idx_) !=
            nvinfer1::DataType::kFLOAT ||
        engine_->getBindingDataType(output_binding_idx_) !=
            nvinfer1::DataType::kFLOAT) {
      EI_LOG_ERROR("TensorRT backend requires FP32 bindings");
      return false;
    }

    const nvinfer1::Dims in_dims =
        engine_->getBindingDimensions(input_binding_idx_);
    if (in_dims.nbDims != 4) {
      EI_LOG_ERROR("TensorRT backend requires 4D NCHW input tensor, got rank "
                   << in_dims.nbDims);
      return false;
    }
    if (in_dims.d[0] >= 0 && in_dims.d[0] != 1) {
      EI_LOG_ERROR(
          "TensorRT backend requires static input batch size 1, got N="
          << in_dims.d[0]);
      return false;
    }
    if (in_dims.d[1] >= 0 && in_dims.d[1] != 3) {
      EI_LOG_ERROR("TensorRT backend requires 3-channel NCHW input, got C="
                   << in_dims.d[1]);
      return false;
    }
    if (in_dims.d[2] == 0 || in_dims.d[3] == 0) {
      EI_LOG_ERROR("TensorRT engine has zero spatial input dimension: "
                   << in_dims.d[3] << "x" << in_dims.d[2]);
      return false;
    }
    if (in_dims.d[2] > 0) {
      input_h_ = static_cast<int>(in_dims.d[2]);
    }
    if (in_dims.d[3] > 0) {
      input_w_ = static_cast<int>(in_dims.d[3]);
    }
    bool dynamic_input = false;
    for (int i = 0; i < in_dims.nbDims; ++i) {
      if (in_dims.d[i] < 0) {
        dynamic_input = true;
      }
    }
    has_dynamic_input_ = dynamic_input;
    engine_max_batch_ = 1;
    if (in_dims.d[0] < 0 && engine_->getNbOptimizationProfiles() > 0) {
      const nvinfer1::Dims max_prof = engine_->getProfileDimensions(
          input_binding_idx_, 0, nvinfer1::OptProfileSelector::kMAX);
      if (max_prof.nbDims >= 1 && max_prof.d[0] > 0) {
        engine_max_batch_ = std::max(1, static_cast<int>(max_prof.d[0]));
      }
    }
    if (dynamic_input) {
      if (!context_->setBindingDimensions(
              input_binding_idx_, nvinfer1::Dims4{1, 3, input_h_, input_w_})) {
        EI_LOG_ERROR("TensorRT setBindingDimensions failed");
        return false;
      }
      current_batch_size_ = 1;
    } else {
      current_batch_size_ = 1;
    }
    const nvinfer1::Dims out_dims =
        context_->getBindingDimensions(output_binding_idx_);
    total_bindings_ = nb_bindings;
#endif

    if (out_dims.nbDims == 3) {
      if (out_dims.d[0] != 1) {
        EI_LOG_ERROR("TensorRT backend requires output batch size 1, got "
                     << out_dims.d[0]);
        return false;
      }
      output_dim1_ = static_cast<int>(out_dims.d[1]);
      output_dim2_ = static_cast<int>(out_dims.d[2]);
    } else if (out_dims.nbDims == 2) {
      output_dim1_ = static_cast<int>(out_dims.d[0]);
      output_dim2_ = static_cast<int>(out_dims.d[1]);
      engine_max_batch_ = 1;
    } else {
      EI_LOG_ERROR("Unsupported TensorRT output tensor rank: "
                   << out_dims.nbDims);
      return false;
    }

    if (output_dim1_ <= 0 || output_dim2_ <= 0) {
      EI_LOG_ERROR("Unresolved TensorRT output tensor dimensions: "
                   << output_dim1_ << "x" << output_dim2_);
      return false;
    }

    engine_max_batch_ = std::max(1, engine_max_batch_);
    if (cfg_.max_batch > engine_max_batch_) {
      EI_LOG_WARN("Configured max_batch=" << cfg_.max_batch
                  << " exceeds TensorRT engine profile max batch="
                  << engine_max_batch_
                  << "; clamping runtime max batch to " << engine_max_batch_);
    }

    single_input_elems_ = static_cast<size_t>(3) *
                          static_cast<size_t>(input_h_) *
                          static_cast<size_t>(input_w_);
    single_input_bytes_ = single_input_elems_ * sizeof(float);
    single_output_elems_ =
        static_cast<size_t>(output_dim1_) * static_cast<size_t>(output_dim2_);
    single_output_bytes_ = single_output_elems_ * sizeof(float);

    resolved_post_cfg_ = cfg_.post_cfg;
    const int expected_channels = 4 + resolved_post_cfg_.num_classes +
                                  3 * resolved_post_cfg_.num_keypoints;
    if (output_dim1_ == expected_channels &&
        output_dim2_ != expected_channels) {
      resolved_post_cfg_.channels_first = true;
    } else if (output_dim2_ == expected_channels &&
               output_dim1_ != expected_channels) {
      resolved_post_cfg_.channels_first = false;
    }
    out_channels_ =
        resolved_post_cfg_.channels_first ? output_dim1_ : output_dim2_;
    out_anchors_ =
        resolved_post_cfg_.channels_first ? output_dim2_ : output_dim1_;
    return true;
  }

  bool AllocateCudaResources() {
    if (!CheckCuda(cudaStreamCreateWithFlags(&infer_stream_,
                                             cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags(infer_stream)")) {
      return false;
    }

    if (!CheckCuda(cudaEventCreate(&ev_pre_start_),
                   "cudaEventCreate(ev_pre_start)") ||
        !CheckCuda(cudaEventCreate(&ev_pre_end_),
                   "cudaEventCreate(ev_pre_end)") ||
        !CheckCuda(cudaEventCreate(&ev_inf_start_),
                   "cudaEventCreate(ev_inf_start)") ||
        !CheckCuda(cudaEventCreate(&ev_inf_end_),
                   "cudaEventCreate(ev_inf_end)") ||
        !CheckCuda(cudaEventCreate(&ev_post_gpu_end_),
                   "cudaEventCreate(ev_post_gpu_end)")) {
      return false;
    }

    const size_t max_b = static_cast<size_t>(engine_max_batch_);
    const size_t batch_input_bytes = max_b * single_input_bytes_;
    const size_t batch_output_bytes = max_b * single_output_bytes_;
    const size_t initial_raw_cap =
        max_b * AlignUp16(std::max<size_t>(
                    single_input_bytes_, static_cast<size_t>(input_w_) *
                                             static_cast<size_t>(input_h_) *
                                             3U));
    const size_t lb_bytes = max_b * sizeof(LetterBoxInfo);
    const size_t counts_bytes = max_b * sizeof(int32_t);
    const size_t cand_bytes = max_b * static_cast<size_t>(kCudaMaxCandidates) *
                              sizeof(CudaRawDetection);

    if (!EnsureRawCapacity(initial_raw_cap, initial_raw_cap)) {
      return false;
    }

    if (!CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_input_),
                              batch_input_bytes),
                   "cudaMalloc(d_input)") ||
        !CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_output_),
                              batch_output_bytes),
                   "cudaMalloc(d_output)") ||
        !CheckCuda(cudaMallocHost(reinterpret_cast<void**>(&h_output_),
                                  batch_output_bytes),
                   "cudaMallocHost(h_output)") ||
        !CheckCuda(
            cudaMalloc(reinterpret_cast<void**>(&d_lb_infos_), lb_bytes),
            "cudaMalloc(d_lb_infos)") ||
        !CheckCuda(cudaMallocHost(reinterpret_cast<void**>(&h_lb_infos_pinned_),
                                  lb_bytes),
                   "cudaMallocHost(h_lb_infos_pinned)") ||
        !CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_cuda_candidates_),
                              cand_bytes),
                   "cudaMalloc(d_cuda_candidates)") ||
        !CheckCuda(cudaMallocHost(
                       reinterpret_cast<void**>(&h_cuda_candidates_),
                       cand_bytes),
                   "cudaMallocHost(h_cuda_candidates)") ||
        !CheckCuda(
            cudaMalloc(reinterpret_cast<void**>(&d_cuda_counts_), counts_bytes),
            "cudaMalloc(d_cuda_counts)") ||
        !CheckCuda(cudaMallocHost(reinterpret_cast<void**>(&h_cuda_counts_),
                                  counts_bytes),
                   "cudaMallocHost(h_cuda_counts)")) {
      return false;
    }
    return true;
  }

  bool EnsureRawCapacity(size_t needed_d_bytes, size_t needed_h_bytes) {
    const bool grow_d =
        (needed_d_bytes > 0 &&
         (d_raw_capacity_bytes_ < needed_d_bytes || d_raw_inputs_ == nullptr));
    const bool grow_h =
        (needed_h_bytes > 0 &&
         (h_raw_capacity_bytes_ < needed_h_bytes || h_raw_pinned_ == nullptr));
    if (!grow_d && !grow_h) {
      return true;
    }

    if (infer_stream_ != nullptr) {
      cudaStreamSynchronize(infer_stream_);
    }

    if (grow_d) {
      if (d_raw_inputs_ != nullptr) {
        cudaFree(d_raw_inputs_);
        d_raw_inputs_ = nullptr;
        d_raw_capacity_bytes_ = 0;
      }
      if (!CheckCuda(cudaMalloc(reinterpret_cast<void**>(&d_raw_inputs_),
                                needed_d_bytes),
                     "cudaMalloc(d_raw_inputs)")) {
        return false;
      }
      d_raw_capacity_bytes_ = needed_d_bytes;
    }

    if (grow_h) {
      if (h_raw_pinned_ != nullptr) {
        cudaFreeHost(h_raw_pinned_);
        h_raw_pinned_ = nullptr;
        h_raw_capacity_bytes_ = 0;
      }
      if (!CheckCuda(cudaMallocHost(reinterpret_cast<void**>(&h_raw_pinned_),
                                    needed_h_bytes),
                     "cudaMallocHost(h_raw_pinned)")) {
        return false;
      }
      h_raw_capacity_bytes_ = needed_h_bytes;
    }
    return true;
  }

  bool EnqueueInference(int batch_size) {
#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
    if (has_dynamic_input_ && current_batch_size_ != batch_size) {
      if (!context_->setInputShape(
              input_tensor_name_.c_str(),
              nvinfer1::Dims4{batch_size, 3, input_h_, input_w_})) {
        EI_LOG_ERROR("TensorRT setInputShape failed for batch_size="
                     << batch_size);
        return false;
      }
      current_batch_size_ = batch_size;
    }
    if (!context_->setTensorAddress(input_tensor_name_.c_str(), d_input_) ||
        !context_->setTensorAddress(output_tensor_name_.c_str(), d_output_)) {
      EI_LOG_ERROR("TensorRT setTensorAddress failed");
      return false;
    }
    if (!context_->enqueueV3(infer_stream_)) {
      EI_LOG_ERROR("TensorRT enqueueV3 returned false");
      return false;
    }
    return true;
#else
    if (has_dynamic_input_ && current_batch_size_ != batch_size) {
      if (!context_->setBindingDimensions(
              input_binding_idx_,
              nvinfer1::Dims4{batch_size, 3, input_h_, input_w_})) {
        EI_LOG_ERROR("TensorRT setBindingDimensions failed for batch_size="
                     << batch_size);
        return false;
      }
      current_batch_size_ = batch_size;
    }
    std::vector<void*> bindings(static_cast<size_t>(total_bindings_), nullptr);
    bindings[static_cast<size_t>(input_binding_idx_)] = d_input_;
    bindings[static_cast<size_t>(output_binding_idx_)] = d_output_;
    if (!context_->enqueueV2(bindings.data(), infer_stream_, nullptr)) {
      EI_LOG_ERROR("TensorRT enqueueV2 returned false");
      return false;
    }
    return true;
#endif
  }

  void ReleaseLocked() {
    if (infer_stream_ != nullptr || initialized_ || d_input_ != nullptr ||
        h_raw_pinned_ != nullptr) {
      cudaSetDevice(cfg_.device_id);
    }
    if (infer_stream_ != nullptr) {
      cudaStreamSynchronize(infer_stream_);
    }

    auto free_device = [](auto*& ptr) {
      if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
      }
    };
    auto free_host = [](auto*& ptr) {
      if (ptr != nullptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
      }
    };
    auto destroy_event = [](cudaEvent_t& ev) {
      if (ev != nullptr) {
        cudaEventDestroy(ev);
        ev = nullptr;
      }
    };

    free_device(d_raw_inputs_);
    free_device(d_input_);
    free_device(d_output_);
    free_device(d_lb_infos_);
    free_device(d_cuda_candidates_);
    free_device(d_cuda_counts_);

    free_host(h_raw_pinned_);
    free_host(h_output_);
    free_host(h_lb_infos_pinned_);
    free_host(h_cuda_candidates_);
    free_host(h_cuda_counts_);

    d_raw_capacity_bytes_ = 0;
    h_raw_capacity_bytes_ = 0;

    destroy_event(ev_pre_start_);
    destroy_event(ev_pre_end_);
    destroy_event(ev_inf_start_);
    destroy_event(ev_inf_end_);
    destroy_event(ev_post_gpu_end_);

    if (infer_stream_ != nullptr) {
      cudaStreamDestroy(infer_stream_);
      infer_stream_ = nullptr;
    }

    // Strict reverse destruction order: context -> engine -> runtime.
    context_.reset();
    engine_.reset();
    runtime_.reset();

    input_tensor_name_.clear();
    output_tensor_name_.clear();
    engine_max_batch_ = 1;
    current_batch_size_ = 0;
    has_dynamic_input_ = false;
    out_channels_ = 0;
    out_anchors_ = 0;
    single_input_elems_ = 0;
    single_input_bytes_ = 0;
    single_output_elems_ = 0;
    single_output_bytes_ = 0;
    initialized_ = false;
  }

  TrtLogger trt_logger_;
  BackendConfig cfg_{};

  // Declared in lifecycle order so automatic destruction is context -> engine -> runtime.
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;

  std::string input_tensor_name_;
  std::string output_tensor_name_;
#if !defined(NV_TENSORRT_MAJOR) || (NV_TENSORRT_MAJOR < 10)
  int32_t input_binding_idx_ = -1;
  int32_t output_binding_idx_ = -1;
  int32_t total_bindings_ = 0;
#endif

  int input_w_ = 640;
  int input_h_ = 640;
  int output_dim1_ = 0;
  int output_dim2_ = 0;
  int out_channels_ = 0;
  int out_anchors_ = 0;
  int engine_max_batch_ = 1;
  int current_batch_size_ = 0;
  bool has_dynamic_input_ = false;
  YoloPostConfig resolved_post_cfg_{};

  size_t single_input_elems_ = 0;
  size_t single_input_bytes_ = 0;
  size_t single_output_elems_ = 0;
  size_t single_output_bytes_ = 0;

  cudaStream_t infer_stream_ = nullptr;
  cudaEvent_t ev_pre_start_ = nullptr;
  cudaEvent_t ev_pre_end_ = nullptr;
  cudaEvent_t ev_inf_start_ = nullptr;
  cudaEvent_t ev_inf_end_ = nullptr;
  cudaEvent_t ev_post_gpu_end_ = nullptr;

  uint8_t* h_raw_pinned_ = nullptr;
  uint8_t* d_raw_inputs_ = nullptr;
  size_t h_raw_capacity_bytes_ = 0;
  size_t d_raw_capacity_bytes_ = 0;

  float* d_input_ = nullptr;
  float* d_output_ = nullptr;
  float* h_output_ = nullptr;

  LetterBoxInfo* d_lb_infos_ = nullptr;
  LetterBoxInfo* h_lb_infos_pinned_ = nullptr;
  CudaRawDetection* d_cuda_candidates_ = nullptr;
  CudaRawDetection* h_cuda_candidates_ = nullptr;
  int32_t* d_cuda_counts_ = nullptr;
  int32_t* h_cuda_counts_ = nullptr;

  bool initialized_ = false;
  mutable std::mutex infer_mu_;
};

}  // namespace

std::unique_ptr<IInferBackend> CreateTrtBackend();

std::unique_ptr<IInferBackend> CreateTrtBackend() {
  return std::make_unique<TrtBackend>();
}

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_TRT
