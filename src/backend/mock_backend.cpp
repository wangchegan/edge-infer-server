#include "edge_infer/infer_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "edge_infer/preprocess.hpp"

namespace edge_infer {
namespace {

constexpr int32_t kMaxSupportedDim = 32768;
constexpr int32_t kMaxSupportedChannels = 16;

double ElapsedMs(std::chrono::steady_clock::time_point start,
                 std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

void PopulateSyntheticKeypoints(Detection& det, int num_keypoints,
                                uint64_t seq_id) {
  if (num_keypoints <= 0) {
    return;
  }
  det.keypoints.reserve(static_cast<size_t>(num_keypoints));
  const float bw = det.x2 - det.x1;
  const float bh = det.y2 - det.y1;
  const float phase =
      static_cast<float>(seq_id % 16U) * (0.01f / 16.0f);  // deterministic tiny offset

  for (int k = 0; k < num_keypoints; ++k) {
    const float t = (num_keypoints > 1)
                        ? static_cast<float>(k) /
                              static_cast<float>(num_keypoints - 1)
                        : 0.5f;
    const float angle = t * 6.28318530718f;
    const float rx = 0.5f + 0.30f * std::cos(angle) + phase;
    const float ry = 0.5f + 0.30f * std::sin(angle) + phase;

    Keypoint kp;
    kp.x = std::clamp(det.x1 + rx * bw, det.x1, det.x2);
    kp.y = std::clamp(det.y1 + ry * bh, det.y1, det.y2);
    kp.score = std::clamp(0.95f - 0.005f * static_cast<float>(k), 0.50f, 0.99f);
    det.keypoints.push_back(kp);
  }
}

class MockBackend final : public IInferBackend {
 public:
  MockBackend() = default;
  ~MockBackend() override { Release(); }

  StatusCode Init(const BackendConfig& cfg) override {
    if (cfg.input_w <= 0 || cfg.input_h <= 0 ||
        cfg.input_w > kMaxSupportedDim || cfg.input_h > kMaxSupportedDim) {
      return StatusCode::kInvalidArg;
    }
    cfg_ = cfg;
    const size_t tensor_elems = static_cast<size_t>(cfg_.input_w) *
                                static_cast<size_t>(cfg_.input_h) * 3U;
    preproc_buf_.assign(tensor_elems, 0.0f);
    initialized_ = true;
    return StatusCode::kOk;
  }

  StatusCode Warmup(int iters) override {
    if (!initialized_) {
      return StatusCode::kBackendError;
    }
    if (iters <= 0) {
      return StatusCode::kOk;
    }
    constexpr int kWarmW = 64;
    constexpr int kWarmH = 64;
    std::vector<uint8_t> dummy(static_cast<size_t>(kWarmW) *
                                   static_cast<size_t>(kWarmH) * 3U,
                               128U);
    for (int i = 0; i < iters; ++i) {
      LetterBoxPreprocessCpu(dummy.data(), kWarmW, kWarmH, preproc_buf_.data(),
                             cfg_.input_w, cfg_.input_h, true);
    }
    return StatusCode::kOk;
  }

  StatusCode Infer(const InferRequest& req, InferResult& res) override {
    const auto t_start = std::chrono::steady_clock::now();
    ResetResult(res, req.seq_id);

    if (!initialized_) {
      res.status = StatusCode::kBackendError;
      res.error_msg = "MockBackend is not initialized";
      res.total_ms = ElapsedMs(t_start, std::chrono::steady_clock::now());
      return res.status;
    }

    if (cfg_.mock_inject_error) {
      res.status = StatusCode::kBackendError;
      res.error_msg = "MockBackend injected error";
      res.total_ms = ElapsedMs(t_start, std::chrono::steady_clock::now());
      return res.status;
    }

    const StatusCode pre_rc = ValidateAndPreprocess(req, res);
    if (pre_rc != StatusCode::kOk) {
      res.total_ms = ElapsedMs(t_start, std::chrono::steady_clock::now());
      return pre_rc;
    }

    // Stage 2: Simulated inference latency (hybrid sleep + steady_clock yield
    // so sub-millisecond delays are accurate even on Windows 15.6ms timer ticks).
    const auto t_inf_start = std::chrono::steady_clock::now();
    if (cfg_.mock_latency_us > 0) {
      SimulateWaitUs(static_cast<int64_t>(cfg_.mock_latency_us));
    }
    const auto t_inf_end = std::chrono::steady_clock::now();
    res.infer_ms = ElapsedMs(t_inf_start, t_inf_end);

    // Stage 3: Deterministic synthetic detections scaled to request dimensions.
    PopulateDetections(req, res);
    res.total_ms = ElapsedMs(t_start, std::chrono::steady_clock::now());
    res.status = StatusCode::kOk;
    return StatusCode::kOk;
  }

  StatusCode InferBatch(const std::vector<const InferRequest*>& reqs,
                        std::vector<InferResult>& results) override {
    const auto t_batch_start = std::chrono::steady_clock::now();
    results.clear();
    results.resize(reqs.size());
    if (reqs.empty()) {
      return StatusCode::kOk;
    }

    if (!initialized_) {
      const double elapsed =
          ElapsedMs(t_batch_start, std::chrono::steady_clock::now());
      for (size_t i = 0; i < reqs.size(); ++i) {
        ResetResult(results[i], reqs[i] != nullptr ? reqs[i]->seq_id : 0ULL);
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "MockBackend is not initialized";
        results[i].total_ms = elapsed;
      }
      return StatusCode::kBackendError;
    }

    if (cfg_.mock_inject_error) {
      const double elapsed =
          ElapsedMs(t_batch_start, std::chrono::steady_clock::now());
      for (size_t i = 0; i < reqs.size(); ++i) {
        ResetResult(results[i], reqs[i] != nullptr ? reqs[i]->seq_id : 0ULL);
        results[i].status = StatusCode::kBackendError;
        results[i].error_msg = "MockBackend injected error";
        results[i].total_ms = elapsed;
      }
      return StatusCode::kBackendError;
    }

    // Stage 1: Validate and preprocess every request in the batch.
    std::vector<uint8_t> valid(reqs.size(), 0U);
    size_t valid_count = 0;
    StatusCode overall = StatusCode::kOk;

    for (size_t i = 0; i < reqs.size(); ++i) {
      if (reqs[i] == nullptr) {
        ResetResult(results[i], 0ULL);
        results[i].status = StatusCode::kInvalidArg;
        results[i].error_msg = "Null request pointer in batch";
        results[i].total_ms =
            ElapsedMs(t_batch_start, std::chrono::steady_clock::now());
        if (overall == StatusCode::kOk) {
          overall = StatusCode::kInvalidArg;
        }
        continue;
      }

      ResetResult(results[i], reqs[i]->seq_id);
      const StatusCode pre_rc = ValidateAndPreprocess(*reqs[i], results[i]);
      if (pre_rc == StatusCode::kOk) {
        valid[i] = 1U;
        ++valid_count;
      } else {
        results[i].total_ms =
            ElapsedMs(t_batch_start, std::chrono::steady_clock::now());
        if (overall == StatusCode::kOk) {
          overall = pre_rc;
        }
      }
    }

    // Stage 2: Execute sub-linear simulated batch inference wait ONCE:
    //   total_us = base_us * (1.0 + 0.35 * (B - 1))
    double batch_infer_ms = 0.0;
    if (valid_count > 0) {
      const auto t_inf_start = std::chrono::steady_clock::now();
      if (cfg_.mock_latency_us > 0) {
        const double total_us =
            static_cast<double>(cfg_.mock_latency_us) *
            (1.0 + 0.35 * static_cast<double>(valid_count - 1U));
        SimulateWaitUs(static_cast<int64_t>(std::llround(total_us)));
      }
      const auto t_inf_end = std::chrono::steady_clock::now();
      batch_infer_ms = ElapsedMs(t_inf_start, t_inf_end);
    }

    // Stage 3: Populate synthetic detections/keypoints for each valid item.
    for (size_t i = 0; i < reqs.size(); ++i) {
      if (valid[i] == 0U) {
        continue;
      }
      results[i].infer_ms = batch_infer_ms;
      PopulateDetections(*reqs[i], results[i]);
      results[i].total_ms =
          ElapsedMs(t_batch_start, std::chrono::steady_clock::now());
      results[i].status = StatusCode::kOk;
    }

    return overall;
  }

  int MaxSupportedBatch() const override { return std::max(1, cfg_.max_batch); }

  std::string Name() const override { return "mock"; }

  void Release() override {
    preproc_buf_.clear();
    preproc_buf_.shrink_to_fit();
    initialized_ = false;
  }

 private:
  static void ResetResult(InferResult& res, uint64_t seq_id) {
    res.seq_id = seq_id;
    res.status = StatusCode::kOk;
    res.error_msg.clear();
    res.detections.clear();
    res.preproc_ms = 0.0;
    res.infer_ms = 0.0;
    res.postproc_ms = 0.0;
    res.total_ms = 0.0;
  }

  static void SimulateWaitUs(int64_t wait_us) {
    if (wait_us <= 0) {
      return;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto target = start + std::chrono::microseconds(wait_us);
#if defined(_WIN32)
    constexpr auto kSleepThreshold = std::chrono::milliseconds(16);
#else
    constexpr auto kSleepThreshold = std::chrono::milliseconds(2);
#endif
    const auto now = std::chrono::steady_clock::now();
    if (target - now > kSleepThreshold) {
      std::this_thread::sleep_for((target - now) - kSleepThreshold);
    }
    while (std::chrono::steady_clock::now() < target) {
      std::this_thread::yield();
    }
  }

  StatusCode ValidateAndPreprocess(const InferRequest& req, InferResult& res) {
    if (req.width <= 0 || req.height <= 0 || req.channels <= 0 ||
        req.width > kMaxSupportedDim || req.height > kMaxSupportedDim ||
        req.channels > kMaxSupportedChannels) {
      res.status = StatusCode::kInvalidArg;
      res.error_msg = "Invalid image dimensions";
      return res.status;
    }

    const uint8_t* payload = req.payload_data();
    const size_t payload_size = req.payload_size();
    if (payload == nullptr || payload_size == 0) {
      res.status = StatusCode::kInvalidArg;
      res.error_msg = "Empty request payload";
      return res.status;
    }

    const size_t pixels =
        static_cast<size_t>(req.width) * static_cast<size_t>(req.height);

    const auto t_pre_start = std::chrono::steady_clock::now();
    if (req.format == PixelFormat::kBgr888 ||
        req.format == PixelFormat::kRgb888) {
      const size_t expected_bytes = pixels * 3U;
      if (req.channels != 3 || payload_size < expected_bytes) {
        res.status = StatusCode::kInvalidArg;
        res.error_msg = "Payload size too small for BGR888/RGB888 image";
        return res.status;
      }
      const bool bgr_to_rgb = (req.format == PixelFormat::kBgr888);
      LetterBoxPreprocessCpu(payload, req.width, req.height,
                             preproc_buf_.data(), cfg_.input_w, cfg_.input_h,
                             bgr_to_rgb);
    } else if (req.format == PixelFormat::kRawNchwFp32) {
      const size_t expected_bytes =
          pixels * static_cast<size_t>(req.channels) * sizeof(float);
      if (payload_size < expected_bytes) {
        res.status = StatusCode::kInvalidArg;
        res.error_msg = "Payload size too small for RawNchwFp32 tensor";
        return res.status;
      }
      const size_t copy_bytes =
          std::min(preproc_buf_.size() * sizeof(float), expected_bytes);
      if (copy_bytes > 0) {
        std::memcpy(preproc_buf_.data(), payload, copy_bytes);
      }
    } else {
      res.status = StatusCode::kInvalidArg;
      res.error_msg = "Unsupported pixel format";
      return res.status;
    }
    const auto t_pre_end = std::chrono::steady_clock::now();
    res.preproc_ms = ElapsedMs(t_pre_start, t_pre_end);
    return StatusCode::kOk;
  }

  void PopulateDetections(const InferRequest& req, InferResult& res) const {
    const auto t_post_start = std::chrono::steady_clock::now();
    const float fw = static_cast<float>(req.width);
    const float fh = static_cast<float>(req.height);
    const int max_dets = std::max(0, cfg_.post_cfg.max_detections);

    auto maybe_add = [&](Detection det) {
      if (static_cast<int>(res.detections.size()) >= max_dets) {
        return;
      }
      if (det.score < cfg_.post_cfg.conf_threshold) {
        return;
      }
      if (cfg_.post_cfg.num_keypoints > 0) {
        PopulateSyntheticKeypoints(det, cfg_.post_cfg.num_keypoints,
                                   req.seq_id);
      }
      res.detections.push_back(std::move(det));
    };

    {
      Detection d0;
      d0.x1 = 0.15f * fw;
      d0.y1 = 0.20f * fh;
      d0.x2 = 0.55f * fw;
      d0.y2 = 0.80f * fh;
      d0.score = 0.92f;
      d0.class_id = 0;
      maybe_add(std::move(d0));
    }

    if (max_dets >= 2) {
      Detection d1;
      d1.x1 = 0.60f * fw;
      d1.y1 = 0.25f * fh;
      d1.x2 = 0.90f * fw;
      d1.y2 = 0.75f * fh;
      d1.score = 0.81f;
      d1.class_id =
          (cfg_.post_cfg.num_keypoints == 0 && cfg_.post_cfg.num_classes > 1)
              ? 1
              : 0;
      maybe_add(std::move(d1));
    }

    const auto t_post_end = std::chrono::steady_clock::now();
    res.postproc_ms = ElapsedMs(t_post_start, t_post_end);
  }

  BackendConfig cfg_{};
  bool initialized_ = false;
  std::vector<float> preproc_buf_;
};

}  // namespace

std::unique_ptr<IInferBackend> CreateMockBackend() {
  return std::make_unique<MockBackend>();
}

}  // namespace edge_infer
