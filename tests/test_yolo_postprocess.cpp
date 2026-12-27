#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "edge_infer/preprocess.hpp"
#include "edge_infer/yolo_postprocess.hpp"
#include "test_framework.hpp"

namespace {

using namespace edge_infer;

std::vector<uint8_t> MakeSolidImage(int w, int h, uint8_t c0, uint8_t c1,
                                    uint8_t c2) {
  std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);
  for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
    img[i * 3U + 0U] = c0;
    img[i * 3U + 1U] = c1;
    img[i * 3U + 2U] = c2;
  }
  return img;
}

}  // namespace

TEST(PreprocessTest, LetterBoxLandscapeAspectBgrToRgbAndPadding) {
  const int src_w = 320;
  const int src_h = 160;
  const int dst_w = 160;
  const int dst_h = 160;
  const uint8_t pad_val = 114U;

  // Solid BGR image: B=20, G=120, R=240
  const auto src = MakeSolidImage(src_w, src_h, 20U, 120U, 240U);
  std::vector<float> dst(3U * static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h),
                         -1.0f);

  const LetterBoxInfo lb = LetterBoxPreprocessCpu(
      src.data(), src_w, src_h, dst.data(), dst_w, dst_h,
      /*bgr_to_rgb=*/true, pad_val);

  EXPECT_NEAR(lb.scale, 0.5f, 1e-5f);
  EXPECT_EQ(lb.pad_x, 0);
  EXPECT_EQ(lb.pad_y, 40);
  EXPECT_EQ(lb.src_w, src_w);
  EXPECT_EQ(lb.src_h, src_h);
  EXPECT_EQ(lb.dst_w, dst_w);
  EXPECT_EQ(lb.dst_h, dst_h);

  const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
  const auto at = [&](int c, int y, int x) -> float {
    return dst[static_cast<size_t>(c) * plane +
               static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
               static_cast<size_t>(x)];
  };

  // Active region center pixel (y=80, x=80): BGR->RGB swapped and normalized
  EXPECT_NEAR(at(0, 80, 80), 240.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(1, 80, 80), 120.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(2, 80, 80), 20.0f / 255.0f, 1e-3f);

  // Top and bottom LetterBox border padding pixels
  const float expected_pad = static_cast<float>(pad_val) / 255.0f;
  for (int c = 0; c < 3; ++c) {
    EXPECT_NEAR(at(c, 10, 80), expected_pad, 1e-4f);
    EXPECT_NEAR(at(c, 150, 80), expected_pad, 1e-4f);
  }

  // Verify bgr_to_rgb=false preserves original channel order (C0=20, C1=120, C2=240)
  LetterBoxPreprocessCpu(src.data(), src_w, src_h, dst.data(), dst_w, dst_h,
                         /*bgr_to_rgb=*/false, pad_val);
  EXPECT_NEAR(at(0, 80, 80), 20.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(1, 80, 80), 120.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(2, 80, 80), 240.0f / 255.0f, 1e-3f);
}

TEST(PreprocessTest, LetterBoxPortraitAspectHorizontalPadding) {
  const int src_w = 80;
  const int src_h = 160;
  const int dst_w = 160;
  const int dst_h = 160;
  const auto src = MakeSolidImage(src_w, src_h, 50U, 100U, 200U);
  std::vector<float> dst(3U * static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h),
                         0.0f);

  const LetterBoxInfo lb = LetterBoxPreprocessCpu(
      src.data(), src_w, src_h, dst.data(), dst_w, dst_h, true, 114U);

  EXPECT_NEAR(lb.scale, 1.0f, 1e-5f);
  EXPECT_EQ(lb.pad_x, 40);
  EXPECT_EQ(lb.pad_y, 0);

  const size_t plane = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
  const auto at = [&](int c, int y, int x) -> float {
    return dst[static_cast<size_t>(c) * plane +
               static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
               static_cast<size_t>(x)];
  };

  // Left and right padding borders
  EXPECT_NEAR(at(0, 80, 10), 114.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(at(1, 80, 150), 114.0f / 255.0f, 1e-4f);
  // Center active pixel (R=200, G=100, B=50)
  EXPECT_NEAR(at(0, 80, 80), 200.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(1, 80, 80), 100.0f / 255.0f, 1e-3f);
  EXPECT_NEAR(at(2, 80, 80), 50.0f / 255.0f, 1e-3f);
}

TEST(YoloPostprocessTest, ComputeIoUBasics) {
  Detection a{100.0f, 100.0f, 200.0f, 200.0f, 0.9f, 0, {}};
  Detection b{100.0f, 100.0f, 200.0f, 200.0f, 0.8f, 0, {}};
  Detection c{300.0f, 300.0f, 400.0f, 400.0f, 0.7f, 0, {}};
  Detection d{150.0f, 100.0f, 250.0f, 200.0f, 0.6f, 0, {}};

  EXPECT_NEAR(ComputeIoU(a, b), 1.0f, 1e-5f);
  EXPECT_NEAR(ComputeIoU(a, c), 0.0f, 1e-5f);
  // Overlap = 50*100 = 5000, Union = 10000 + 10000 - 5000 = 15000 -> 1/3
  EXPECT_NEAR(ComputeIoU(a, d), 1.0f / 3.0f, 1e-5f);
}

TEST(YoloPostprocessTest, DecodeYoloV8DetNmsAndInverseLetterBox) {
  constexpr int kNumChannels = 84;
  constexpr int kNumAnchors = 10;
  std::vector<float> tensor(static_cast<size_t>(kNumChannels * kNumAnchors), 0.0f);

  auto set_cf = [&](int ch, int anchor, float val) {
    tensor[static_cast<size_t>(ch * kNumAnchors + anchor)] = val;
  };

  // Source 1280x960 letterboxed to 640x640 -> scale=0.5, pad_x=0, pad_y=80
  LetterBoxInfo lb;
  lb.scale = 0.5f;
  lb.pad_x = 0;
  lb.pad_y = 80;
  lb.src_w = 1280;
  lb.src_h = 960;
  lb.dst_w = 640;
  lb.dst_h = 640;

  // Anchor 0: class 0, score 0.90, lb box [150, 230, 250, 330] -> src [300, 300, 500, 500]
  set_cf(0, 0, 200.0f);
  set_cf(1, 0, 280.0f);
  set_cf(2, 0, 100.0f);
  set_cf(3, 0, 100.0f);
  set_cf(4 + 0, 0, 0.90f);

  // Anchor 1: overlapping duplicate of Anchor 0 (same class 0, lower score 0.70)
  // IoU ~ 0.82 > 0.45 -> must be suppressed by NMS.
  set_cf(0, 1, 205.0f);
  set_cf(1, 1, 285.0f);
  set_cf(2, 1, 100.0f);
  set_cf(3, 1, 100.0f);
  set_cf(4 + 0, 1, 0.70f);

  // Anchor 2: distinct location & class 2, score 0.80, lb box [460, 340, 540, 460]
  // -> src [920, 520, 1080, 760]
  set_cf(0, 2, 500.0f);
  set_cf(1, 2, 400.0f);
  set_cf(2, 2, 80.0f);
  set_cf(3, 2, 120.0f);
  set_cf(4 + 2, 2, 0.80f);

  // Anchor 3: below confidence threshold (0.10 < 0.25) -> filtered out
  set_cf(0, 3, 100.0f);
  set_cf(1, 3, 150.0f);
  set_cf(2, 3, 40.0f);
  set_cf(3, 3, 40.0f);
  set_cf(4 + 5, 3, 0.10f);

  YoloPostConfig cfg;
  cfg.conf_threshold = 0.25f;
  cfg.nms_threshold = 0.45f;
  cfg.num_classes = 80;
  cfg.num_keypoints = 0;
  cfg.max_detections = 100;
  cfg.channels_first = true;

  const auto dets =
      DecodeYoloV8Output(tensor.data(), kNumChannels, kNumAnchors, lb, cfg);

  ASSERT_EQ(dets.size(), 2U);

  // Highest score first (class 0, score 0.90)
  EXPECT_EQ(dets[0].class_id, 0);
  EXPECT_NEAR(dets[0].score, 0.90f, 1e-4f);
  EXPECT_NEAR(dets[0].x1, 300.0f, 1e-2f);
  EXPECT_NEAR(dets[0].y1, 300.0f, 1e-2f);
  EXPECT_NEAR(dets[0].x2, 500.0f, 1e-2f);
  EXPECT_NEAR(dets[0].y2, 500.0f, 1e-2f);
  EXPECT_TRUE(dets[0].keypoints.empty());

  // Second detection (class 2, score 0.80)
  EXPECT_EQ(dets[1].class_id, 2);
  EXPECT_NEAR(dets[1].score, 0.80f, 1e-4f);
  EXPECT_NEAR(dets[1].x1, 920.0f, 1e-2f);
  EXPECT_NEAR(dets[1].y1, 520.0f, 1e-2f);
  EXPECT_NEAR(dets[1].x2, 1080.0f, 1e-2f);
  EXPECT_NEAR(dets[1].y2, 760.0f, 1e-2f);
}

TEST(YoloPostprocessTest, DecodeYoloV8Pose17KeypointsUnLetterBox) {
  constexpr int kNumKeypoints = 17;
  constexpr int kNumChannels = 4 + 1 + kNumKeypoints * 3;  // 56
  constexpr int kNumAnchors = 6;
  std::vector<float> tensor(static_cast<size_t>(kNumChannels * kNumAnchors), 0.0f);

  auto set_cf = [&](int ch, int anchor, float val) {
    tensor[static_cast<size_t>(ch * kNumAnchors + anchor)] = val;
  };

  LetterBoxInfo lb;
  lb.scale = 0.5f;
  lb.pad_x = 0;
  lb.pad_y = 80;
  lb.src_w = 1280;
  lb.src_h = 960;
  lb.dst_w = 640;
  lb.dst_h = 640;

  // Place valid person pose detection at anchor 2
  const int a = 2;
  set_cf(0, a, 320.0f);  // cx
  set_cf(1, a, 320.0f);  // cy
  set_cf(2, a, 200.0f);  // w -> lb [220, 420] -> src [440, 840]
  set_cf(3, a, 300.0f);  // h -> lb [170, 470] -> src [180, 780]
  set_cf(4, a, 0.95f);   // person score

  for (int k = 0; k < kNumKeypoints; ++k) {
    const float kx = 240.0f + static_cast<float>(k) * 5.0f;
    const float ky = 200.0f + static_cast<float>(k) * 8.0f;
    const float kconf = 0.50f + static_cast<float>(k) * 0.02f;
    set_cf(5 + k * 3 + 0, a, kx);
    set_cf(5 + k * 3 + 1, a, ky);
    set_cf(5 + k * 3 + 2, a, kconf);
  }

  YoloPostConfig cfg;
  cfg.conf_threshold = 0.25f;
  cfg.nms_threshold = 0.45f;
  cfg.num_classes = 1;
  cfg.num_keypoints = kNumKeypoints;
  cfg.channels_first = true;

  const auto dets =
      DecodeYoloV8Output(tensor.data(), kNumChannels, kNumAnchors, lb, cfg);

  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 0);
  EXPECT_NEAR(dets[0].score, 0.95f, 1e-4f);
  EXPECT_NEAR(dets[0].x1, 440.0f, 1e-2f);
  EXPECT_NEAR(dets[0].y1, 180.0f, 1e-2f);
  EXPECT_NEAR(dets[0].x2, 840.0f, 1e-2f);
  EXPECT_NEAR(dets[0].y2, 780.0f, 1e-2f);

  ASSERT_EQ(dets[0].keypoints.size(), static_cast<size_t>(kNumKeypoints));
  for (int k = 0; k < kNumKeypoints; ++k) {
    const float expected_x =
        (240.0f + static_cast<float>(k) * 5.0f - static_cast<float>(lb.pad_x)) /
        lb.scale;
    const float expected_y =
        (200.0f + static_cast<float>(k) * 8.0f - static_cast<float>(lb.pad_y)) /
        lb.scale;
    const float expected_s = 0.50f + static_cast<float>(k) * 0.02f;
    EXPECT_NEAR(dets[0].keypoints[static_cast<size_t>(k)].x, expected_x, 1e-2f);
    EXPECT_NEAR(dets[0].keypoints[static_cast<size_t>(k)].y, expected_y, 1e-2f);
    EXPECT_NEAR(dets[0].keypoints[static_cast<size_t>(k)].score, expected_s, 1e-4f);
  }
}

TEST(YoloPostprocessTest, EvaluatePredictionDriftExactAndPerturbed) {
  Detection ref_det;
  ref_det.x1 = 100.0f;
  ref_det.y1 = 100.0f;
  ref_det.x2 = 200.0f;
  ref_det.y2 = 200.0f;
  ref_det.score = 0.90f;
  ref_det.class_id = 0;
  ref_det.keypoints = {Keypoint{150.0f, 150.0f, 0.92f}};

  const std::vector<std::vector<Detection>> ref_preds = {{ref_det}};

  // 1. Identical reference vs candidate -> zero drift
  {
    const auto m = EvaluatePredictionDrift(ref_preds, ref_preds, 0.5f);
    EXPECT_EQ(m.total_ref_boxes, 1U);
    EXPECT_EQ(m.matched_boxes, 1U);
    EXPECT_NEAR(m.match_rate, 1.0, 1e-6);
    EXPECT_NEAR(m.mean_iou, 1.0, 1e-6);
    EXPECT_NEAR(m.score_mae, 0.0, 1e-6);
    EXPECT_NEAR(m.keypoint_l2_px, 0.0, 1e-6);
  }

  // 2. Slightly perturbed candidate -> exact analytic IoU, score MAE, keypoint L2
  {
    Detection cand_det = ref_det;
    cand_det.x1 += 10.0f;  // [110, 100, 210, 200] -> IoU = 9000 / 11000
    cand_det.x2 += 10.0f;
    cand_det.score = 0.85f;  // |0.90 - 0.85| = 0.05
    cand_det.keypoints[0].x = 153.0f;  // dx = 3
    cand_det.keypoints[0].y = 154.0f;  // dy = 4 -> L2 = 5.0 px

    const std::vector<std::vector<Detection>> cand_preds = {{cand_det}};
    const auto m = EvaluatePredictionDrift(ref_preds, cand_preds, 0.5f);

    EXPECT_EQ(m.total_ref_boxes, 1U);
    EXPECT_EQ(m.matched_boxes, 1U);
    EXPECT_NEAR(m.match_rate, 1.0, 1e-6);
    EXPECT_NEAR(m.mean_iou, 9.0 / 11.0, 1e-4);
    EXPECT_NEAR(m.score_mae, 0.05, 1e-4);
    EXPECT_NEAR(m.keypoint_l2_px, 5.0, 1e-4);
  }

  // 3. Partial match rate when one reference box is missed
  {
    Detection ref2 = ref_det;
    ref2.x1 = 400.0f;
    ref2.y1 = 400.0f;
    ref2.x2 = 500.0f;
    ref2.y2 = 500.0f;
    ref2.class_id = 1;
    const std::vector<std::vector<Detection>> two_refs = {{ref_det, ref2}};
    const std::vector<std::vector<Detection>> one_cand = {{ref_det}};
    const auto m = EvaluatePredictionDrift(two_refs, one_cand, 0.5f);
    EXPECT_EQ(m.total_ref_boxes, 2U);
    EXPECT_EQ(m.matched_boxes, 1U);
    EXPECT_NEAR(m.match_rate, 0.5, 1e-6);
  }
}

TEST(YoloPostprocessTest, DecodeFromCudaCandidatesMatchesCpuDecode) {
  auto build_cuda_candidates = [](const std::vector<float>& tensor,
                                  int num_channels, int num_anchors,
                                  const LetterBoxInfo& lb,
                                  const YoloPostConfig& cfg) {
    const int num_kpts = std::max(0, cfg.num_keypoints);
    const int avail_classes = num_channels - 4 - num_kpts * 3;
    const int class_count =
        (cfg.num_classes > 0 && cfg.num_classes < avail_classes)
            ? cfg.num_classes
            : avail_classes;
    const int kpt_offset = 4 + avail_classes;
    const float inv_scale = 1.0f / lb.scale;
    const float pad_x = static_cast<float>(lb.pad_x);
    const float pad_y = static_cast<float>(lb.pad_y);
    const float max_x = static_cast<float>(lb.src_w);
    const float max_y = static_cast<float>(lb.src_h);

    auto at = [&](int ch, int anchor) -> float {
      return tensor[static_cast<size_t>(ch * num_anchors + anchor)];
    };

    std::vector<CudaRawDetection> cands;
    // Iterate in reverse order to verify DecodeFromCudaCandidates sorts by score.
    for (int i = num_anchors - 1; i >= 0; --i) {
      float best_score = -1.0f;
      int best_class = 0;
      for (int c = 0; c < class_count; ++c) {
        const float s = at(4 + c, i);
        if (s > best_score) {
          best_score = s;
          best_class = c;
        }
      }
      if (best_score < cfg.conf_threshold) {
        continue;
      }
      const float cx = at(0, i);
      const float cy = at(1, i);
      const float w = at(2, i);
      const float h = at(3, i);
      if (w <= 0.0f || h <= 0.0f) {
        continue;
      }
      const float x1 =
          std::clamp((cx - 0.5f * w - pad_x) * inv_scale, 0.0f, max_x);
      const float y1 =
          std::clamp((cy - 0.5f * h - pad_y) * inv_scale, 0.0f, max_y);
      const float x2 =
          std::clamp((cx + 0.5f * w - pad_x) * inv_scale, 0.0f, max_x);
      const float y2 =
          std::clamp((cy + 0.5f * h - pad_y) * inv_scale, 0.0f, max_y);
      if (x2 <= x1 || y2 <= y1) {
        continue;
      }

      CudaRawDetection cand{};
      cand.x1 = x1;
      cand.y1 = y1;
      cand.x2 = x2;
      cand.y2 = y2;
      cand.score = best_score;
      cand.class_id = best_class;
      cand.num_keypoints = num_kpts;
      for (int k = 0; k < num_kpts; ++k) {
        const int base = kpt_offset + k * 3;
        cand.keypoints[k * 3 + 0] =
            std::clamp((at(base + 0, i) - pad_x) * inv_scale, 0.0f, max_x);
        cand.keypoints[k * 3 + 1] =
            std::clamp((at(base + 1, i) - pad_y) * inv_scale, 0.0f, max_y);
        cand.keypoints[k * 3 + 2] = at(base + 2, i);
      }
      cands.push_back(cand);
    }
    return cands;
  };

  LetterBoxInfo lb;
  lb.scale = 0.5f;
  lb.pad_x = 0;
  lb.pad_y = 80;
  lb.src_w = 1280;
  lb.src_h = 960;
  lb.dst_w = 640;
  lb.dst_h = 640;

  // 1. Multi-class YOLOv8 Detection (class-aware NMS + score sort + max_dets)
  {
    constexpr int kNumChannels = 84;
    constexpr int kNumAnchors = 8;
    std::vector<float> tensor(static_cast<size_t>(kNumChannels * kNumAnchors),
                              0.0f);
    auto set_cf = [&](int ch, int a, float v) {
      tensor[static_cast<size_t>(ch * kNumAnchors + a)] = v;
    };

    // Anchor 0: class 0, score 0.90
    set_cf(0, 0, 200.0f);
    set_cf(1, 0, 280.0f);
    set_cf(2, 0, 100.0f);
    set_cf(3, 0, 100.0f);
    set_cf(4 + 0, 0, 0.90f);

    // Anchor 1: overlapping duplicate of class 0, score 0.70 (suppressed)
    set_cf(0, 1, 205.0f);
    set_cf(1, 1, 285.0f);
    set_cf(2, 1, 100.0f);
    set_cf(3, 1, 100.0f);
    set_cf(4 + 0, 1, 0.70f);

    // Anchor 2: overlapping DIFFERENT class 1, score 0.75 (must survive NMS)
    set_cf(0, 2, 202.0f);
    set_cf(1, 2, 282.0f);
    set_cf(2, 2, 100.0f);
    set_cf(3, 2, 100.0f);
    set_cf(4 + 1, 2, 0.75f);

    // Anchor 3: distinct location class 2, score 0.80
    set_cf(0, 3, 500.0f);
    set_cf(1, 3, 400.0f);
    set_cf(2, 3, 80.0f);
    set_cf(3, 3, 120.0f);
    set_cf(4 + 2, 3, 0.80f);

    // Anchor 4: low confidence 0.10 (filtered)
    set_cf(0, 4, 120.0f);
    set_cf(1, 4, 160.0f);
    set_cf(2, 4, 50.0f);
    set_cf(3, 4, 50.0f);
    set_cf(4 + 3, 4, 0.10f);

    YoloPostConfig cfg;
    cfg.conf_threshold = 0.25f;
    cfg.nms_threshold = 0.45f;
    cfg.num_classes = 80;
    cfg.num_keypoints = 0;
    cfg.max_detections = 100;
    cfg.channels_first = true;

    const auto cpu_dets =
        DecodeYoloV8Output(tensor.data(), kNumChannels, kNumAnchors, lb, cfg);
    const auto cands =
        build_cuda_candidates(tensor, kNumChannels, kNumAnchors, lb, cfg);
    const auto cuda_dets = DecodeFromCudaCandidates(
        cands.data(), static_cast<int>(cands.size()), cfg);

    ASSERT_EQ(cpu_dets.size(), 3U);
    ASSERT_EQ(cuda_dets.size(), cpu_dets.size());
    for (size_t i = 0; i < cpu_dets.size(); ++i) {
      EXPECT_EQ(cuda_dets[i].class_id, cpu_dets[i].class_id);
      EXPECT_NEAR(cuda_dets[i].score, cpu_dets[i].score, 1e-5f);
      EXPECT_NEAR(cuda_dets[i].x1, cpu_dets[i].x1, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].y1, cpu_dets[i].y1, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].x2, cpu_dets[i].x2, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].y2, cpu_dets[i].y2, 1e-3f);
      EXPECT_TRUE(cuda_dets[i].keypoints.empty());
    }

    // Verify max_detections truncation and empty/null handling.
    cfg.max_detections = 2;
    const auto cpu_trunc =
        DecodeYoloV8Output(tensor.data(), kNumChannels, kNumAnchors, lb, cfg);
    const auto cuda_trunc = DecodeFromCudaCandidates(
        cands.data(), static_cast<int>(cands.size()), cfg);
    ASSERT_EQ(cuda_trunc.size(), 2U);
    ASSERT_EQ(cuda_trunc.size(), cpu_trunc.size());
    EXPECT_EQ(cuda_trunc[0].class_id, cpu_trunc[0].class_id);
    EXPECT_EQ(cuda_trunc[1].class_id, cpu_trunc[1].class_id);
    EXPECT_TRUE(DecodeFromCudaCandidates(nullptr, 0, cfg).empty());
  }

  // 2. YOLOv8 Pose (17 keypoints) with NMS + keypoint parity
  {
    constexpr int kNumKeypoints = 17;
    constexpr int kNumChannels = 4 + 1 + kNumKeypoints * 3;  // 56
    constexpr int kNumAnchors = 6;
    std::vector<float> tensor(static_cast<size_t>(kNumChannels * kNumAnchors),
                              0.0f);
    auto set_cf = [&](int ch, int a, float v) {
      tensor[static_cast<size_t>(ch * kNumAnchors + a)] = v;
    };

    auto populate_pose_anchor = [&](int a, float cx, float cy, float w, float h,
                                    float score, float kpt_base_x,
                                    float kpt_base_y) {
      set_cf(0, a, cx);
      set_cf(1, a, cy);
      set_cf(2, a, w);
      set_cf(3, a, h);
      set_cf(4, a, score);
      for (int k = 0; k < kNumKeypoints; ++k) {
        set_cf(5 + k * 3 + 0, a, kpt_base_x + static_cast<float>(k) * 4.0f);
        set_cf(5 + k * 3 + 1, a, kpt_base_y + static_cast<float>(k) * 6.0f);
        set_cf(5 + k * 3 + 2, a, 0.55f + static_cast<float>(k) * 0.02f);
      }
    };

    // Person A (highest score) + overlapping duplicate (suppressed) + Person B
    populate_pose_anchor(1, 200.0f, 300.0f, 140.0f, 240.0f, 0.94f, 150.0f,
                         200.0f);
    populate_pose_anchor(2, 204.0f, 303.0f, 140.0f, 240.0f, 0.72f, 152.0f,
                         202.0f);
    populate_pose_anchor(4, 480.0f, 340.0f, 120.0f, 200.0f, 0.85f, 430.0f,
                         250.0f);
    populate_pose_anchor(5, 100.0f, 120.0f, 80.0f, 80.0f, 0.12f, 90.0f, 110.0f);

    YoloPostConfig cfg;
    cfg.conf_threshold = 0.25f;
    cfg.nms_threshold = 0.45f;
    cfg.num_classes = 1;
    cfg.num_keypoints = kNumKeypoints;
    cfg.max_detections = 100;
    cfg.channels_first = true;

    const auto cpu_dets =
        DecodeYoloV8Output(tensor.data(), kNumChannels, kNumAnchors, lb, cfg);
    const auto cands =
        build_cuda_candidates(tensor, kNumChannels, kNumAnchors, lb, cfg);
    const auto cuda_dets = DecodeFromCudaCandidates(
        cands.data(), static_cast<int>(cands.size()), cfg);

    ASSERT_EQ(cpu_dets.size(), 2U);
    ASSERT_EQ(cuda_dets.size(), cpu_dets.size());
    for (size_t i = 0; i < cpu_dets.size(); ++i) {
      EXPECT_EQ(cuda_dets[i].class_id, cpu_dets[i].class_id);
      EXPECT_NEAR(cuda_dets[i].score, cpu_dets[i].score, 1e-5f);
      EXPECT_NEAR(cuda_dets[i].x1, cpu_dets[i].x1, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].y1, cpu_dets[i].y1, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].x2, cpu_dets[i].x2, 1e-3f);
      EXPECT_NEAR(cuda_dets[i].y2, cpu_dets[i].y2, 1e-3f);
      ASSERT_EQ(cuda_dets[i].keypoints.size(),
                static_cast<size_t>(kNumKeypoints));
      ASSERT_EQ(cuda_dets[i].keypoints.size(), cpu_dets[i].keypoints.size());
      for (size_t k = 0; k < cpu_dets[i].keypoints.size(); ++k) {
        EXPECT_NEAR(cuda_dets[i].keypoints[k].x, cpu_dets[i].keypoints[k].x,
                    1e-3f);
        EXPECT_NEAR(cuda_dets[i].keypoints[k].y, cpu_dets[i].keypoints[k].y,
                    1e-3f);
        EXPECT_NEAR(cuda_dets[i].keypoints[k].score,
                    cpu_dets[i].keypoints[k].score, 1e-5f);
      }
    }
  }
}
