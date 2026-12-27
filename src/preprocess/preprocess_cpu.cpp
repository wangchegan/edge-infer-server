#include "edge_infer/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace edge_infer {

LetterBoxInfo LetterBoxPreprocessCpu(const uint8_t* src_img, int src_w,
                                     int src_h, float* dst_nchw, int dst_w,
                                     int dst_h, bool bgr_to_rgb,
                                     uint8_t pad_val) {
  LetterBoxInfo info;
  info.src_w = src_w;
  info.src_h = src_h;
  info.dst_w = dst_w;
  info.dst_h = dst_h;

  if (src_img == nullptr || dst_nchw == nullptr || src_w <= 0 || src_h <= 0 ||
      dst_w <= 0 || dst_h <= 0) {
    info.scale = 1.0f;
    info.pad_x = 0;
    info.pad_y = 0;
    return info;
  }

  const float scale_x = static_cast<float>(dst_w) / static_cast<float>(src_w);
  const float scale_y = static_cast<float>(dst_h) / static_cast<float>(src_h);
  const float scale = std::min(scale_x, scale_y);

  const int new_w = std::clamp(
      static_cast<int>(std::lround(static_cast<float>(src_w) * scale)), 1,
      dst_w);
  const int new_h = std::clamp(
      static_cast<int>(std::lround(static_cast<float>(src_h) * scale)), 1,
      dst_h);

  const int pad_x = (dst_w - new_w) / 2;
  const int pad_y = (dst_h - new_h) / 2;

  info.scale = scale;
  info.pad_x = pad_x;
  info.pad_y = pad_y;

  constexpr float kInv255 = 1.0f / 255.0f;
  const float pad_norm = static_cast<float>(pad_val) * kInv255;

  const size_t dst_w_sz = static_cast<size_t>(dst_w);
  const size_t plane_size = dst_w_sz * static_cast<size_t>(dst_h);
  float* dst_c0 = dst_nchw;
  float* dst_c1 = dst_nchw + plane_size;
  float* dst_c2 = dst_nchw + plane_size * 2U;

  // Source channel mapping into output planes [0, 1, 2].
  const int sc0 = bgr_to_rgb ? 2 : 0;
  const int sc1 = 1;
  const int sc2 = bgr_to_rgb ? 0 : 2;

  // Precompute horizontal bilinear interpolation coordinates & weights.
  struct InterpCoord {
    int i0;
    int i1;
    float w0;
    float w1;
  };
  std::vector<InterpCoord> x_map(static_cast<size_t>(new_w));
  const float x_ratio = static_cast<float>(src_w) / static_cast<float>(new_w);
  const float max_src_x = static_cast<float>(src_w - 1);
  for (int rx = 0; rx < new_w; ++rx) {
    const float sx =
        std::clamp((static_cast<float>(rx) + 0.5f) * x_ratio - 0.5f, 0.0f,
                   max_src_x);
    const int x0 = static_cast<int>(std::floor(sx));
    const int x1 = std::min(x0 + 1, src_w - 1);
    const float wx1 = sx - static_cast<float>(x0);
    x_map[static_cast<size_t>(rx)] = InterpCoord{x0, x1, 1.0f - wx1, wx1};
  }

  const float y_ratio = static_cast<float>(src_h) / static_cast<float>(new_h);
  const float max_src_y = static_cast<float>(src_h - 1);
  const size_t src_stride = static_cast<size_t>(src_w) * 3U;
  const int roi_x_end = pad_x + new_w;
  const int roi_y_end = pad_y + new_h;

  for (int dy = 0; dy < dst_h; ++dy) {
    const size_t row_off = static_cast<size_t>(dy) * dst_w_sz;
    float* out0 = dst_c0 + row_off;
    float* out1 = dst_c1 + row_off;
    float* out2 = dst_c2 + row_off;

    if (dy < pad_y || dy >= roi_y_end) {
      std::fill_n(out0, dst_w_sz, pad_norm);
      std::fill_n(out1, dst_w_sz, pad_norm);
      std::fill_n(out2, dst_w_sz, pad_norm);
      continue;
    }

    if (pad_x > 0) {
      const size_t left_pad = static_cast<size_t>(pad_x);
      std::fill_n(out0, left_pad, pad_norm);
      std::fill_n(out1, left_pad, pad_norm);
      std::fill_n(out2, left_pad, pad_norm);
    }

    if (roi_x_end < dst_w) {
      const size_t right_off = static_cast<size_t>(roi_x_end);
      const size_t right_pad = static_cast<size_t>(dst_w - roi_x_end);
      std::fill_n(out0 + right_off, right_pad, pad_norm);
      std::fill_n(out1 + right_off, right_pad, pad_norm);
      std::fill_n(out2 + right_off, right_pad, pad_norm);
    }

    const int ry = dy - pad_y;
    const float sy =
        std::clamp((static_cast<float>(ry) + 0.5f) * y_ratio - 0.5f, 0.0f,
                   max_src_y);
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = std::min(y0 + 1, src_h - 1);
    const float wy1 = sy - static_cast<float>(y0);
    const float wy0 = 1.0f - wy1;

    const uint8_t* row0 = src_img + static_cast<size_t>(y0) * src_stride;
    const uint8_t* row1 = src_img + static_cast<size_t>(y1) * src_stride;

    for (int rx = 0; rx < new_w; ++rx) {
      const InterpCoord& xc = x_map[static_cast<size_t>(rx)];
      const uint8_t* p00 = row0 + static_cast<size_t>(xc.i0) * 3U;
      const uint8_t* p01 = row0 + static_cast<size_t>(xc.i1) * 3U;
      const uint8_t* p10 = row1 + static_cast<size_t>(xc.i0) * 3U;
      const uint8_t* p11 = row1 + static_cast<size_t>(xc.i1) * 3U;

      const float w00 = wy0 * xc.w0;
      const float w01 = wy0 * xc.w1;
      const float w10 = wy1 * xc.w0;
      const float w11 = wy1 * xc.w1;

      const size_t dx = static_cast<size_t>(pad_x + rx);
      out0[dx] = (w00 * static_cast<float>(p00[sc0]) +
                  w01 * static_cast<float>(p01[sc0]) +
                  w10 * static_cast<float>(p10[sc0]) +
                  w11 * static_cast<float>(p11[sc0])) *
                 kInv255;
      out1[dx] = (w00 * static_cast<float>(p00[sc1]) +
                  w01 * static_cast<float>(p01[sc1]) +
                  w10 * static_cast<float>(p10[sc1]) +
                  w11 * static_cast<float>(p11[sc1])) *
                 kInv255;
      out2[dx] = (w00 * static_cast<float>(p00[sc2]) +
                  w01 * static_cast<float>(p01[sc2]) +
                  w10 * static_cast<float>(p10[sc2]) +
                  w11 * static_cast<float>(p11[sc2])) *
                 kInv255;
    }
  }

  return info;
}

}  // namespace edge_infer
