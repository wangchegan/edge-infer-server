#pragma once

#include <cstdint>

namespace edge_infer {

struct LetterBoxInfo {
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
  int src_w = 0;
  int src_h = 0;
  int dst_w = 0;
  int dst_h = 0;
};

// Pure C++17 bilinear LetterBox + optional BGR->RGB + [0,1] normalization + HWC->CHW.
LetterBoxInfo LetterBoxPreprocessCpu(const uint8_t* src_img, int src_w,
                                     int src_h, float* dst_nchw, int dst_w,
                                     int dst_h, bool bgr_to_rgb = true,
                                     uint8_t pad_val = 114);

#ifdef EDGE_INFER_ENABLE_CUDA
// Fused CUDA kernel: bilinear LetterBox + optional BGR->RGB + [0,1] norm + HWC->CHW.
// `cuda_stream` is a `cudaStream_t` passed as void* to keep public headers CUDA-free.
// If `out_ok` is non-null, sets `*out_ok` to true iff kernel launch succeeded.
LetterBoxInfo LaunchLetterBoxPreprocessCuda(const uint8_t* d_src_img, int src_w,
                                            int src_h, float* d_dst_nchw,
                                            int dst_w, int dst_h,
                                            void* cuda_stream,
                                            bool bgr_to_rgb = true,
                                            uint8_t pad_val = 114,
                                            bool* out_ok = nullptr);
#endif

}  // namespace edge_infer
