#include "edge_infer/yolo_postprocess.hpp"

#ifdef EDGE_INFER_ENABLE_CUDA

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "edge_infer/logger.hpp"

namespace edge_infer {

namespace {

static_assert(sizeof(int32_t) == sizeof(int),
              "atomicAdd requires 32-bit int matching int32_t");

__device__ __forceinline__ float ClampFloat(float val, float lo, float hi) {
  return fminf(fmaxf(val, lo), hi);
}

__device__ __forceinline__ float ReadTensorVal(const float* batch_out,
                                               size_t ch_sz, size_t anc_sz,
                                               size_t anchor_idx, int ch,
                                               bool channels_first) {
  if (channels_first) {
    return batch_out[static_cast<size_t>(ch) * anc_sz + anchor_idx];
  }
  return batch_out[anchor_idx * ch_sz + static_cast<size_t>(ch)];
}

__global__ void YoloV8DecodeFilterKernel(
    const float* __restrict__ d_output, int batch_size, int num_channels,
    int num_anchors, const LetterBoxInfo* __restrict__ d_lb_infos,
    float conf_threshold, int class_count, int kpt_offset, int effective_kpts,
    bool channels_first, CudaRawDetection* __restrict__ d_candidates,
    int32_t* __restrict__ d_counts, int max_candidates) {
  const int a = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int b = static_cast<int>(blockIdx.y);
  if (b >= batch_size || a >= num_anchors) {
    return;
  }

  const LetterBoxInfo lb = d_lb_infos[b];
  if (lb.scale <= 0.0f || lb.src_w <= 0 || lb.src_h <= 0) {
    return;
  }

  const size_t ch_sz = static_cast<size_t>(num_channels);
  const size_t anc_sz = static_cast<size_t>(num_anchors);
  const float* batch_out =
      d_output + static_cast<size_t>(b) * (ch_sz * anc_sz);
  const size_t anchor_idx = static_cast<size_t>(a);

  float best_score = -CUDART_INF_F;
  int best_cls = 0;
  for (int c = 0; c < class_count; ++c) {
    const float s = ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx, 4 + c,
                                  channels_first);
    if (s > best_score) {
      best_score = s;
      best_cls = c;
    }
  }

  if (!isfinite(best_score) || best_score < conf_threshold) {
    return;
  }

  const float cx =
      ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx, 0, channels_first);
  const float cy =
      ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx, 1, channels_first);
  const float w =
      ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx, 2, channels_first);
  const float h =
      ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx, 3, channels_first);
  if (!isfinite(cx) || !isfinite(cy) || !isfinite(w) || !isfinite(h) ||
      w <= 0.0f || h <= 0.0f) {
    return;
  }

  const float inv_scale = 1.0f / lb.scale;
  const float pad_x_f = static_cast<float>(lb.pad_x);
  const float pad_y_f = static_cast<float>(lb.pad_y);
  const float max_x = static_cast<float>(lb.src_w);
  const float max_y = static_cast<float>(lb.src_h);

  const float half_w = 0.5f * w;
  const float half_h = 0.5f * h;
  const float x1 = ClampFloat((cx - half_w - pad_x_f) * inv_scale, 0.0f, max_x);
  const float y1 = ClampFloat((cy - half_h - pad_y_f) * inv_scale, 0.0f, max_y);
  const float x2 = ClampFloat((cx + half_w - pad_x_f) * inv_scale, 0.0f, max_x);
  const float y2 = ClampFloat((cy + half_h - pad_y_f) * inv_scale, 0.0f, max_y);
  if (x2 <= x1 || y2 <= y1) {
    return;
  }

  const int slot = atomicAdd(reinterpret_cast<int*>(&d_counts[b]), 1);
  if (slot < 0 || slot >= max_candidates) {
    return;
  }

  CudaRawDetection& out =
      d_candidates[static_cast<size_t>(b) *
                       static_cast<size_t>(max_candidates) +
                   static_cast<size_t>(slot)];
  out.x1 = x1;
  out.y1 = y1;
  out.x2 = x2;
  out.y2 = y2;
  out.score = best_score;
  out.class_id = static_cast<int32_t>(best_cls);
  out.num_keypoints = static_cast<int32_t>(effective_kpts);
  out.pad = 0;

  if (effective_kpts > 0) {
    for (int k = 0; k < effective_kpts; ++k) {
      const int base = kpt_offset + k * 3;
      const float raw_kx = ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx,
                                         base + 0, channels_first);
      const float raw_ky = ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx,
                                         base + 1, channels_first);
      const float raw_ks = ReadTensorVal(batch_out, ch_sz, anc_sz, anchor_idx,
                                         base + 2, channels_first);
      out.keypoints[k * 3 + 0] =
          isfinite(raw_kx)
              ? ClampFloat((raw_kx - pad_x_f) * inv_scale, 0.0f, max_x)
              : 0.0f;
      out.keypoints[k * 3 + 1] =
          isfinite(raw_ky)
              ? ClampFloat((raw_ky - pad_y_f) * inv_scale, 0.0f, max_y)
              : 0.0f;
      out.keypoints[k * 3 + 2] = isfinite(raw_ks) ? raw_ks : 0.0f;
    }
  }
}

}  // namespace

bool LaunchYoloV8DecodeFilterCuda(const float* d_output, int batch_size,
                                  int num_channels, int num_anchors,
                                  const LetterBoxInfo* d_lb_infos,
                                  const YoloPostConfig& cfg,
                                  CudaRawDetection* d_candidates,
                                  int32_t* d_counts, int max_candidates,
                                  void* cuda_stream) {
  if (d_output == nullptr || d_lb_infos == nullptr || d_candidates == nullptr ||
      d_counts == nullptr || batch_size <= 0 || batch_size > 65535 ||
      num_channels < 5 || num_anchors <= 0 || max_candidates <= 0 ||
      cfg.num_keypoints < 0 || cfg.num_keypoints > kCudaMaxKeypoints) {
    EI_LOG_ERROR("LaunchYoloV8DecodeFilterCuda invalid arguments: batch="
                 << batch_size << " channels=" << num_channels
                 << " anchors=" << num_anchors
                 << " max_candidates=" << max_candidates
                 << " num_keypoints=" << cfg.num_keypoints);
    return false;
  }

  auto stream = static_cast<cudaStream_t>(cuda_stream);
  const cudaError_t memset_err = cudaMemsetAsync(
      d_counts, 0, static_cast<size_t>(batch_size) * sizeof(int32_t), stream);
  if (memset_err != cudaSuccess) {
    EI_LOG_ERROR("LaunchYoloV8DecodeFilterCuda cudaMemsetAsync failed: "
                 << cudaGetErrorString(memset_err));
    return false;
  }

  const int requested_kpts = cfg.num_keypoints;
  const int kpt_channels = requested_kpts * 3;
  int avail_classes = 0;
  int kpt_offset = num_channels;
  int effective_kpts = 0;

  if (requested_kpts > 0 && num_channels >= 4 + 1 + kpt_channels) {
    avail_classes = num_channels - 4 - kpt_channels;
    kpt_offset = 4 + avail_classes;
    effective_kpts = requested_kpts;
  } else {
    avail_classes = num_channels - 4;
    kpt_offset = num_channels;
    effective_kpts = 0;
  }

  int class_count = avail_classes;
  if (cfg.num_classes > 0 && cfg.num_classes < class_count) {
    class_count = cfg.num_classes;
  }
  if (class_count <= 0) {
    return true;
  }
  if (effective_kpts > 0 &&
      (4 + class_count + effective_kpts * 3 > num_channels ||
       kpt_offset + effective_kpts * 3 > num_channels)) {
    effective_kpts = 0;
  }

  constexpr int kThreads = 256;
  const dim3 block(static_cast<unsigned int>(kThreads), 1U);
  const dim3 grid(
      static_cast<unsigned int>((num_anchors + kThreads - 1) / kThreads),
      static_cast<unsigned int>(batch_size));

  YoloV8DecodeFilterKernel<<<grid, block, 0, stream>>>(
      d_output, batch_size, num_channels, num_anchors, d_lb_infos,
      cfg.conf_threshold, class_count, kpt_offset, effective_kpts,
      cfg.channels_first, d_candidates, d_counts, max_candidates);

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    EI_LOG_ERROR("YoloV8DecodeFilterKernel launch failed: "
                 << cudaGetErrorString(err));
    return false;
  }
  return true;
}

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_CUDA
