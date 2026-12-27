#include "edge_infer/yolo_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace edge_infer {

namespace {

std::vector<Detection> SortAndNmsCandidates(std::vector<Detection>& candidates,
                                            const YoloPostConfig& cfg) {
  if (candidates.empty() || cfg.max_detections <= 0) {
    return {};
  }

  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const Detection& lhs, const Detection& rhs) {
                     if (lhs.score != rhs.score) {
                       return lhs.score > rhs.score;
                     }
                     if (lhs.class_id != rhs.class_id) {
                       return lhs.class_id < rhs.class_id;
                     }
                     if (lhs.x1 != rhs.x1) {
                       return lhs.x1 < rhs.x1;
                     }
                     if (lhs.y1 != rhs.y1) {
                       return lhs.y1 < rhs.y1;
                     }
                     if (lhs.x2 != rhs.x2) {
                       return lhs.x2 < rhs.x2;
                     }
                     return lhs.y2 < rhs.y2;
                   });

  std::vector<Detection> results;
  results.reserve(
      std::min(candidates.size(), static_cast<size_t>(cfg.max_detections)));

  for (auto& cand : candidates) {
    bool suppressed = false;
    for (const auto& kept : results) {
      if (kept.class_id == cand.class_id &&
          ComputeIoU(kept, cand) > cfg.nms_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      results.push_back(std::move(cand));
      if (static_cast<int>(results.size()) >= cfg.max_detections) {
        break;
      }
    }
  }

  return results;
}

}  // namespace

float ComputeIoU(const Detection& a, const Detection& b) {
  const float inter_x1 = std::max(a.x1, b.x1);
  const float inter_y1 = std::max(a.y1, b.y1);
  const float inter_x2 = std::min(a.x2, b.x2);
  const float inter_y2 = std::min(a.y2, b.y2);

  const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
  const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
  const float inter_area = inter_w * inter_h;
  if (inter_area <= 0.0f) {
    return 0.0f;
  }

  const float area_a =
      std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b =
      std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float union_area = area_a + area_b - inter_area;
  if (union_area <= 1e-12f) {
    return 0.0f;
  }
  return inter_area / union_area;
}

std::vector<Detection> DecodeYoloV8Output(const float* output, int num_channels,
                                          int num_anchors,
                                          const LetterBoxInfo& lb,
                                          const YoloPostConfig& cfg) {
  if (output == nullptr || num_channels <= 4 || num_anchors <= 0 ||
      cfg.max_detections <= 0 || lb.scale <= 0.0f || lb.src_w <= 0 ||
      lb.src_h <= 0) {
    return {};
  }

  const int num_kpts = std::max(0, cfg.num_keypoints);
  const int kpt_channels = num_kpts * 3;
  if (num_channels < 4 + 1 + kpt_channels) {
    return {};
  }

  const int avail_classes = num_channels - 4 - kpt_channels;
  const int kpt_offset = 4 + avail_classes;
  int class_count = avail_classes;
  if (cfg.num_classes > 0 && cfg.num_classes < class_count) {
    class_count = cfg.num_classes;
  }
  if (class_count <= 0) {
    return {};
  }

  const size_t ch_sz = static_cast<size_t>(num_channels);
  const size_t anc_sz = static_cast<size_t>(num_anchors);
  const bool channels_first = cfg.channels_first;

  auto at = [output, ch_sz, anc_sz, channels_first](int ch,
                                                    int anchor) -> float {
    if (channels_first) {
      return output[static_cast<size_t>(ch) * anc_sz +
                    static_cast<size_t>(anchor)];
    }
    return output[static_cast<size_t>(anchor) * ch_sz +
                  static_cast<size_t>(ch)];
  };

  const float inv_scale = 1.0f / lb.scale;
  const float pad_x_f = static_cast<float>(lb.pad_x);
  const float pad_y_f = static_cast<float>(lb.pad_y);
  const float max_x = static_cast<float>(lb.src_w);
  const float max_y = static_cast<float>(lb.src_h);

  std::vector<Detection> candidates;
  candidates.reserve(64);

  for (int i = 0; i < num_anchors; ++i) {
    float best_score = -std::numeric_limits<float>::infinity();
    int best_class = 0;
    for (int c = 0; c < class_count; ++c) {
      const float s = at(4 + c, i);
      if (s > best_score) {
        best_score = s;
        best_class = c;
      }
    }

    if (!std::isfinite(best_score) || best_score < cfg.conf_threshold) {
      continue;
    }

    const float cx = at(0, i);
    const float cy = at(1, i);
    const float w = at(2, i);
    const float h = at(3, i);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) ||
        !std::isfinite(h) || w <= 0.0f || h <= 0.0f) {
      continue;
    }

    const float half_w = 0.5f * w;
    const float half_h = 0.5f * h;
    const float x1 =
        std::clamp((cx - half_w - pad_x_f) * inv_scale, 0.0f, max_x);
    const float y1 =
        std::clamp((cy - half_h - pad_y_f) * inv_scale, 0.0f, max_y);
    const float x2 =
        std::clamp((cx + half_w - pad_x_f) * inv_scale, 0.0f, max_x);
    const float y2 =
        std::clamp((cy + half_h - pad_y_f) * inv_scale, 0.0f, max_y);
    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    Detection det;
    det.x1 = x1;
    det.y1 = y1;
    det.x2 = x2;
    det.y2 = y2;
    det.score = best_score;
    det.class_id = best_class;

    if (num_kpts > 0) {
      det.keypoints.reserve(static_cast<size_t>(num_kpts));
      for (int k = 0; k < num_kpts; ++k) {
        const int base = kpt_offset + k * 3;
        Keypoint kp;
        const float kx = at(base + 0, i);
        const float ky = at(base + 1, i);
        const float ks = at(base + 2, i);
        kp.x = std::isfinite(kx)
                   ? std::clamp((kx - pad_x_f) * inv_scale, 0.0f, max_x)
                   : 0.0f;
        kp.y = std::isfinite(ky)
                   ? std::clamp((ky - pad_y_f) * inv_scale, 0.0f, max_y)
                   : 0.0f;
        kp.score = std::isfinite(ks) ? ks : 0.0f;
        det.keypoints.push_back(kp);
      }
    }

    candidates.push_back(std::move(det));
  }

  return SortAndNmsCandidates(candidates, cfg);
}

std::vector<Detection> DecodeFromCudaCandidates(
    const CudaRawDetection* candidates, int count, const YoloPostConfig& cfg) {
  if (candidates == nullptr || count <= 0 || cfg.max_detections <= 0) {
    return {};
  }

  std::vector<Detection> dets;
  dets.reserve(static_cast<size_t>(count));

  for (int i = 0; i < count; ++i) {
    const CudaRawDetection& raw = candidates[i];
    if (!std::isfinite(raw.score) || !std::isfinite(raw.x1) ||
        !std::isfinite(raw.y1) || !std::isfinite(raw.x2) ||
        !std::isfinite(raw.y2) || raw.x2 <= raw.x1 || raw.y2 <= raw.y1) {
      continue;
    }

    Detection det;
    det.x1 = raw.x1;
    det.y1 = raw.y1;
    det.x2 = raw.x2;
    det.y2 = raw.y2;
    det.score = raw.score;
    det.class_id = raw.class_id;

    const int num_kpts =
        std::min(static_cast<int>(raw.num_keypoints), kCudaMaxKeypoints);
    if (num_kpts > 0) {
      det.keypoints.reserve(static_cast<size_t>(num_kpts));
      for (int k = 0; k < num_kpts; ++k) {
        Keypoint kp;
        const float kx = raw.keypoints[k * 3 + 0];
        const float ky = raw.keypoints[k * 3 + 1];
        const float ks = raw.keypoints[k * 3 + 2];
        kp.x = std::isfinite(kx) ? kx : 0.0f;
        kp.y = std::isfinite(ky) ? ky : 0.0f;
        kp.score = std::isfinite(ks) ? ks : 0.0f;
        det.keypoints.push_back(kp);
      }
    }

    dets.push_back(std::move(det));
  }

  return SortAndNmsCandidates(dets, cfg);
}

QuantEvalMetrics EvaluatePredictionDrift(
    const std::vector<std::vector<Detection>>& ref_preds,
    const std::vector<std::vector<Detection>>& cand_preds,
    float iou_match_thresh) {
  QuantEvalMetrics metrics;
  double iou_sum = 0.0;
  double score_err_sum = 0.0;
  double kpt_l2_sum = 0.0;
  size_t total_kpts = 0;

  struct MatchPair {
    float iou;
    size_t ref_idx;
    size_t cand_idx;
  };

  for (size_t frame_idx = 0; frame_idx < ref_preds.size(); ++frame_idx) {
    const auto& refs = ref_preds[frame_idx];
    metrics.total_ref_boxes += refs.size();
    if (refs.empty() || frame_idx >= cand_preds.size() ||
        cand_preds[frame_idx].empty()) {
      continue;
    }

    const auto& cands = cand_preds[frame_idx];
    std::vector<MatchPair> pairs;
    pairs.reserve(refs.size());

    for (size_t r = 0; r < refs.size(); ++r) {
      for (size_t c = 0; c < cands.size(); ++c) {
        if (refs[r].class_id != cands[c].class_id) {
          continue;
        }
        const float iou = ComputeIoU(refs[r], cands[c]);
        if (iou >= iou_match_thresh) {
          pairs.push_back(MatchPair{iou, r, c});
        }
      }
    }

    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const MatchPair& lhs, const MatchPair& rhs) {
                       return lhs.iou > rhs.iou;
                     });

    std::vector<bool> ref_used(refs.size(), false);
    std::vector<bool> cand_used(cands.size(), false);

    for (const auto& pair : pairs) {
      if (ref_used[pair.ref_idx] || cand_used[pair.cand_idx]) {
        continue;
      }
      ref_used[pair.ref_idx] = true;
      cand_used[pair.cand_idx] = true;

      const Detection& ref_det = refs[pair.ref_idx];
      const Detection& cand_det = cands[pair.cand_idx];

      ++metrics.matched_boxes;
      iou_sum += static_cast<double>(pair.iou);
      score_err_sum += std::abs(static_cast<double>(ref_det.score) -
                                static_cast<double>(cand_det.score));

      const size_t kpt_n =
          std::min(ref_det.keypoints.size(), cand_det.keypoints.size());
      for (size_t k = 0; k < kpt_n; ++k) {
        const double dx = static_cast<double>(ref_det.keypoints[k].x) -
                          static_cast<double>(cand_det.keypoints[k].x);
        const double dy = static_cast<double>(ref_det.keypoints[k].y) -
                          static_cast<double>(cand_det.keypoints[k].y);
        kpt_l2_sum += std::sqrt(dx * dx + dy * dy);
        ++total_kpts;
      }
    }
  }

  if (metrics.total_ref_boxes > 0) {
    metrics.match_rate = static_cast<double>(metrics.matched_boxes) /
                         static_cast<double>(metrics.total_ref_boxes);
  }
  if (metrics.matched_boxes > 0) {
    metrics.mean_iou = iou_sum / static_cast<double>(metrics.matched_boxes);
    metrics.score_mae =
        score_err_sum / static_cast<double>(metrics.matched_boxes);
  }
  if (total_kpts > 0) {
    metrics.keypoint_l2_px = kpt_l2_sum / static_cast<double>(total_kpts);
  }
  return metrics;
}

}  // namespace edge_infer
