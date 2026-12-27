#pragma once

#ifdef EDGE_INFER_ENABLE_TRT

#include <NvInfer.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edge_infer {

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#endif

// Shared INT8 PTQ calibration core supporting OpenCV image loading, native PPM
// decoding, deterministic synthetic fallback, and persistent binary cache I/O.
class Int8CalibCore {
 public:
  Int8CalibCore(int batch_size, int input_w, int input_h,
                std::string calib_dir, std::string cache_path,
                int max_calib_images = 128);
  ~Int8CalibCore() noexcept;

  Int8CalibCore(const Int8CalibCore&) = delete;
  Int8CalibCore& operator=(const Int8CalibCore&) = delete;

  int32_t getBatchSize() const noexcept;
  bool getBatch(void* bindings[], const char* names[],
                int32_t nbBindings) noexcept;
  const void* readCalibrationCache(size_t& length) noexcept;
  void writeCalibrationCache(const void* cache, size_t length) noexcept;

  bool ok() const noexcept { return device_input_ != nullptr; }
  size_t num_samples() const noexcept { return total_samples_; }

 private:
  void DiscoverCalibrationImages();
  bool LoadAndPreprocessSample(size_t sample_idx, float* dst_nchw) const;
  void SynthesizeAndPreprocessSample(size_t sample_idx, float* dst_nchw) const;

  int batch_size_ = 1;
  int input_w_ = 640;
  int input_h_ = 640;
  int max_calib_images_ = 128;
  size_t single_image_floats_ = 0;
  size_t batch_bytes_ = 0;

  std::string calib_dir_;
  std::string cache_path_;

  std::vector<std::string> image_paths_;
  bool use_synthetic_ = false;
  size_t total_samples_ = 0;
  size_t batch_idx_ = 0;

  std::vector<float> host_batch_buf_;
  void* device_input_ = nullptr;
  std::vector<char> calib_cache_;
};

class Int8EntropyCalibrator final : public nvinfer1::IInt8EntropyCalibrator2 {
 public:
  Int8EntropyCalibrator(int batch_size, int input_w, int input_h,
                        std::string calib_dir, std::string cache_path,
                        int max_calib_images = 128)
      : core_(batch_size, input_w, input_h, std::move(calib_dir),
              std::move(cache_path), max_calib_images) {}

  int32_t getBatchSize() const noexcept override { return core_.getBatchSize(); }
  bool getBatch(void* bindings[], const char* names[],
                int32_t nbBindings) noexcept override {
    return core_.getBatch(bindings, names, nbBindings);
  }
  const void* readCalibrationCache(size_t& length) noexcept override {
    return core_.readCalibrationCache(length);
  }
  void writeCalibrationCache(const void* cache,
                             size_t length) noexcept override {
    core_.writeCalibrationCache(cache, length);
  }
  bool ok() const noexcept { return core_.ok(); }
  size_t num_samples() const noexcept { return core_.num_samples(); }

 private:
  Int8CalibCore core_;
};

class Int8MinMaxCalibrator final : public nvinfer1::IInt8MinMaxCalibrator {
 public:
  Int8MinMaxCalibrator(int batch_size, int input_w, int input_h,
                       std::string calib_dir, std::string cache_path,
                       int max_calib_images = 128)
      : core_(batch_size, input_w, input_h, std::move(calib_dir),
              std::move(cache_path), max_calib_images) {}

  int32_t getBatchSize() const noexcept override { return core_.getBatchSize(); }
  bool getBatch(void* bindings[], const char* names[],
                int32_t nbBindings) noexcept override {
    return core_.getBatch(bindings, names, nbBindings);
  }
  const void* readCalibrationCache(size_t& length) noexcept override {
    return core_.readCalibrationCache(length);
  }
  void writeCalibrationCache(const void* cache,
                             size_t length) noexcept override {
    core_.writeCalibrationCache(cache, length);
  }
  bool ok() const noexcept { return core_.ok(); }
  size_t num_samples() const noexcept { return core_.num_samples(); }

 private:
  Int8CalibCore core_;
};

#if defined(NV_TENSORRT_MAJOR) && (NV_TENSORRT_MAJOR >= 10)
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#endif

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_TRT
