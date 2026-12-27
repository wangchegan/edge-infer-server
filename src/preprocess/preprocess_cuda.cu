#include "edge_infer/preprocess.hpp"

#ifdef EDGE_INFER_ENABLE_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "edge_infer/logger.hpp"

namespace edge_infer {

namespace {

__global__ void LetterBoxBilinearNchwKernel(
    const uint8_t* __restrict__ d_src_img, int src_w, int src_h,
    float* __restrict__ d_dst_nchw, int dst_w, int dst_h, int pad_x, int pad_y,
    int new_w, int new_h, float inv_scale_x, float inv_scale_y, bool bgr_to_rgb,
    uint8_t pad_val) {
  const int dx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int dy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (dx >= dst_w || dy >= dst_h) {
    return;
  }

  const size_t plane_size =
      static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
  const size_t dst_idx =
      static_cast<size_t>(dy) * static_cast<size_t>(dst_w) +
      static_cast<size_t>(dx);
  constexpr float kInv255 = 1.0f / 255.0f;

  // Pixels outside the active LetterBox content region receive constant padding.
  if (dx < pad_x || dx >= pad_x + new_w || dy < pad_y || dy >= pad_y + new_h) {
    const float fill = static_cast<float>(pad_val) * kInv255;
    d_dst_nchw[dst_idx] = fill;
    d_dst_nchw[plane_size + dst_idx] = fill;
    d_dst_nchw[2 * plane_size + dst_idx] = fill;
    return;
  }

  // Pixel-center aligned coordinate mapping matching OpenCV INTER_LINEAR.
  const float src_x_raw =
      (static_cast<float>(dx - pad_x) + 0.5f) * inv_scale_x - 0.5f;
  const float src_y_raw =
      (static_cast<float>(dy - pad_y) + 0.5f) * inv_scale_y - 0.5f;

  const float max_x = static_cast<float>(src_w - 1);
  const float max_y = static_cast<float>(src_h - 1);
  const float fx = fminf(fmaxf(src_x_raw, 0.0f), max_x);
  const float fy = fminf(fmaxf(src_y_raw, 0.0f), max_y);

  const int x0 = static_cast<int>(floorf(fx));
  const int y0 = static_cast<int>(floorf(fy));
  const int x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
  const int y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);

  const float wx = fx - static_cast<float>(x0);
  const float wy = fy - static_cast<float>(y0);
  const float one_minus_wx = 1.0f - wx;
  const float one_minus_wy = 1.0f - wy;

  const float w00 = one_minus_wx * one_minus_wy;
  const float w01 = wx * one_minus_wy;
  const float w10 = one_minus_wx * wy;
  const float w11 = wx * wy;

  const size_t row0 = static_cast<size_t>(y0) * static_cast<size_t>(src_w);
  const size_t row1 = static_cast<size_t>(y1) * static_cast<size_t>(src_w);

  const uint8_t* p00 = d_src_img + (row0 + static_cast<size_t>(x0)) * 3;
  const uint8_t* p01 = d_src_img + (row0 + static_cast<size_t>(x1)) * 3;
  const uint8_t* p10 = d_src_img + (row1 + static_cast<size_t>(x0)) * 3;
  const uint8_t* p11 = d_src_img + (row1 + static_cast<size_t>(x1)) * 3;

  const float c0 = (w00 * static_cast<float>(p00[0]) +
                    w01 * static_cast<float>(p01[0]) +
                    w10 * static_cast<float>(p10[0]) +
                    w11 * static_cast<float>(p11[0])) *
                   kInv255;
  const float c1 = (w00 * static_cast<float>(p00[1]) +
                    w01 * static_cast<float>(p01[1]) +
                    w10 * static_cast<float>(p10[1]) +
                    w11 * static_cast<float>(p11[1])) *
                   kInv255;
  const float c2 = (w00 * static_cast<float>(p00[2]) +
                    w01 * static_cast<float>(p01[2]) +
                    w10 * static_cast<float>(p10[2]) +
                    w11 * static_cast<float>(p11[2])) *
                   kInv255;

  if (bgr_to_rgb) {
    d_dst_nchw[dst_idx] = c2;
    d_dst_nchw[plane_size + dst_idx] = c1;
    d_dst_nchw[2 * plane_size + dst_idx] = c0;
  } else {
    d_dst_nchw[dst_idx] = c0;
    d_dst_nchw[plane_size + dst_idx] = c1;
    d_dst_nchw[2 * plane_size + dst_idx] = c2;
  }
}

}  // namespace

LetterBoxInfo LaunchLetterBoxPreprocessCuda(const uint8_t* d_src_img, int src_w,
                                            int src_h, float* d_dst_nchw,
                                            int dst_w, int dst_h,
                                            void* cuda_stream, bool bgr_to_rgb,
                                            uint8_t pad_val, bool* out_ok) {
  if (out_ok != nullptr) {
    *out_ok = false;
  }

  LetterBoxInfo info;
  info.src_w = src_w;
  info.src_h = src_h;
  info.dst_w = dst_w;
  info.dst_h = dst_h;

  if (d_src_img == nullptr || d_dst_nchw == nullptr || src_w <= 0 ||
      src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    EI_LOG_ERROR("LaunchLetterBoxPreprocessCuda invalid arguments: src=("
                 << src_w << "x" << src_h << ") dst=(" << dst_w << "x" << dst_h
                 << ")");
    return info;
  }

  const float scale_x =
      static_cast<float>(dst_w) / static_cast<float>(src_w);
  const float scale_y =
      static_cast<float>(dst_h) / static_cast<float>(src_h);
  const float scale = (scale_x < scale_y) ? scale_x : scale_y;

  const int new_w = std::max(
      1, std::min(dst_w, static_cast<int>(
                             std::round(static_cast<float>(src_w) * scale))));
  const int new_h = std::max(
      1, std::min(dst_h, static_cast<int>(
                             std::round(static_cast<float>(src_h) * scale))));
  const int pad_x = (dst_w - new_w) / 2;
  const int pad_y = (dst_h - new_h) / 2;

  info.scale = scale;
  info.pad_x = pad_x;
  info.pad_y = pad_y;

  const float inv_scale_x =
      static_cast<float>(src_w) / static_cast<float>(new_w);
  const float inv_scale_y =
      static_cast<float>(src_h) / static_cast<float>(new_h);

  const dim3 block(16U, 16U);
  const dim3 grid(static_cast<unsigned int>((dst_w + 15) / 16),
                  static_cast<unsigned int>((dst_h + 15) / 16));
  auto stream = static_cast<cudaStream_t>(cuda_stream);

  LetterBoxBilinearNchwKernel<<<grid, block, 0, stream>>>(
      d_src_img, src_w, src_h, d_dst_nchw, dst_w, dst_h, pad_x, pad_y, new_w,
      new_h, inv_scale_x, inv_scale_y, bgr_to_rgb, pad_val);

  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    EI_LOG_ERROR("LetterBoxBilinearNchwKernel launch failed: "
                 << cudaGetErrorString(err));
    return info;
  }

  if (out_ok != nullptr) {
    *out_ok = true;
  }
  return info;
}

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_CUDA
