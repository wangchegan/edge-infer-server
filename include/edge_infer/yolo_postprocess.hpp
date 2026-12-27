#pragma once

#include <cstdint>
#include <vector>

#include "edge_infer/preprocess.hpp"
#include "edge_infer/types.hpp"

namespace edge_infer {

constexpr int kCudaMaxKeypoints = 21;
constexpr int kCudaMaxCandidates = 1024;

struct alignas(16) CudaRawDetection {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int32_t class_id = 0;
  int32_t num_keypoints = 0;
  int32_t pad = 0;
  float keypoints[kCudaMaxKeypoints * 3] = {};
};

struct YoloPostConfig {
  float conf_threshold = 0.25f;
  float nms_threshold = 0.45f;
  int num_classes = 80;
  int num_keypoints = 0;  // 0 for YOLOv8-det; 17 or 21 for YOLOv8-pose
  int max_detections = 100;
  bool channels_first = true;  // true: [C, N] (standard YOLOv8 export), false: [N, C]
};

float ComputeIoU(const Detection& a, const Detection& b);

// Decodes YOLOv8 detection or pose raw tensor into source-image-space Detections.
std::vector<Detection> DecodeYoloV8Output(const float* output, int num_channels,
                                          int num_anchors,
                                          const LetterBoxInfo& lb,
                                          const YoloPostConfig& cfg);

// Applies score sorting, class-aware NMS, and max_detections truncation to
// pre-filtered candidates produced by LaunchYoloV8DecodeFilterCuda.
std::vector<Detection> DecodeFromCudaCandidates(
    const CudaRawDetection* candidates, int count, const YoloPostConfig& cfg);

#ifdef EDGE_INFER_ENABLE_CUDA
// Batched GPU YOLOv8 decode + confidence filtering + inverse LetterBox kernel.
// Filters [batch_size, C, N] on device so only compact surviving candidates
// (< 4 KB typical vs 2.8 MB raw tensor) need to be copied D2H.
// `d_lb_infos` holds `batch_size` LetterBoxInfo structs in device memory.
// `d_counts` holds `batch_size` int32_t atomic counters (reset internally).
// `d_candidates` holds `batch_size * max_candidates` CudaRawDetection slots.
bool LaunchYoloV8DecodeFilterCuda(const float* d_output, int batch_size,
                                  int num_channels, int num_anchors,
                                  const LetterBoxInfo* d_lb_infos,
                                  const YoloPostConfig& cfg,
                                  CudaRawDetection* d_candidates,
                                  int32_t* d_counts, int max_candidates,
                                  void* cuda_stream);
#endif

struct QuantEvalMetrics {
  double match_rate = 0.0;
  double mean_iou = 0.0;
  double score_mae = 0.0;
  double keypoint_l2_px = 0.0;
  size_t total_ref_boxes = 0;
  size_t matched_boxes = 0;
};

// Evaluates quantization drift between reference (e.g. FP32) and candidate (e.g. FP16/INT8).
QuantEvalMetrics EvaluatePredictionDrift(
    const std::vector<std::vector<Detection>>& ref_preds,
    const std::vector<std::vector<Detection>>& cand_preds,
    float iou_match_thresh = 0.5f);

}  // namespace edge_infer
