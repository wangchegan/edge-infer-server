#include "trt_calibrator.hpp"

#ifdef EDGE_INFER_ENABLE_TRT

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef EDGE_INFER_ENABLE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

#include "edge_infer/logger.hpp"
#include "edge_infer/preprocess.hpp"

namespace edge_infer {

namespace {

std::string ToLowerCopy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

bool HasSupportedImageExt(const std::filesystem::path& p) {
  const std::string ext = ToLowerCopy(p.extension().string());
#ifdef EDGE_INFER_ENABLE_OPENCV
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
         ext == ".ppm";
#else
  return ext == ".ppm";
#endif
}

bool HasAnyImageExt(const std::filesystem::path& p) {
  const std::string ext = ToLowerCopy(p.extension().string());
  return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
         ext == ".ppm";
}

#ifndef EDGE_INFER_ENABLE_OPENCV
bool ReadNextPpmToken(std::istream& is, std::string& token) {
  token.clear();
  char ch = '\0';
  while (is.get(ch)) {
    if (ch == '#') {
      std::string dummy;
      std::getline(is, dummy);
      continue;
    }
    if (!std::isspace(static_cast<unsigned char>(ch))) {
      token.push_back(ch);
      break;
    }
  }
  if (token.empty()) {
    return false;
  }
  while (true) {
    const int next = is.peek();
    if (next == std::char_traits<char>::eof()) {
      break;
    }
    if (next == '#' || std::isspace(static_cast<unsigned char>(next))) {
      break;
    }
    is.get(ch);
    token.push_back(ch);
  }
  return true;
}

// Lightweight native PPM (P6 binary / P3 ASCII) RGB888 loader for OpenCV-free
// builds.
bool LoadPpmRgb(const std::string& path, std::vector<uint8_t>& rgb_out,
                int& width_out, int& height_out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }

  std::string magic;
  std::string w_str;
  std::string h_str;
  std::string maxval_str;
  if (!ReadNextPpmToken(ifs, magic) || !ReadNextPpmToken(ifs, w_str) ||
      !ReadNextPpmToken(ifs, h_str) || !ReadNextPpmToken(ifs, maxval_str)) {
    return false;
  }
  if (magic != "P6" && magic != "P3") {
    return false;
  }

  int w = 0;
  int h = 0;
  int maxval = 0;
  try {
    w = std::stoi(w_str);
    h = std::stoi(h_str);
    maxval = std::stoi(maxval_str);
  } catch (...) {
    return false;
  }

  if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || maxval <= 0 ||
      maxval > 65535) {
    return false;
  }

  const size_t total_bytes =
      static_cast<size_t>(w) * static_cast<size_t>(h) * 3U;
  rgb_out.resize(total_bytes);

  if (magic == "P6") {
    // Per Netpbm P6 specification, consume only a single whitespace separator
    // (or a \r\n pair for CRLF headers, or an attached #comment line) right
    // after maxval so leading binary pixel bytes (e.g. 0x09/0x0a/0x20) are
    // never skipped or misaligned.
    char sep = '\0';
    if (!ifs.get(sep)) {
      return false;
    }
    if (sep == '#') {
      std::string dummy;
      std::getline(ifs, dummy);
    } else if (std::isspace(static_cast<unsigned char>(sep))) {
      if (sep == '\r' && ifs.peek() == '\n') {
        ifs.get(sep);
      }
    } else {
      return false;
    }

    if (maxval <= 255) {
      ifs.read(reinterpret_cast<char*>(rgb_out.data()),
               static_cast<std::streamsize>(total_bytes));
      if (static_cast<size_t>(ifs.gcount()) != total_bytes) {
        return false;
      }
      if (maxval != 255) {
        for (uint8_t& px : rgb_out) {
          px = static_cast<uint8_t>(
              (static_cast<uint32_t>(px) * 255U) /
              static_cast<uint32_t>(maxval));
        }
      }
    } else {
      // 16-bit big-endian P6
      std::vector<uint8_t> raw16(total_bytes * 2U);
      ifs.read(reinterpret_cast<char*>(raw16.data()),
               static_cast<std::streamsize>(raw16.size()));
      if (static_cast<size_t>(ifs.gcount()) != raw16.size()) {
        return false;
      }
      for (size_t i = 0; i < total_bytes; ++i) {
        const uint32_t val = (static_cast<uint32_t>(raw16[2 * i]) << 8U) |
                             static_cast<uint32_t>(raw16[2 * i + 1]);
        rgb_out[i] = static_cast<uint8_t>(
            std::min<uint32_t>(255U, (val * 255U) /
                                         static_cast<uint32_t>(maxval)));
      }
    }
  } else {
    // P3 ASCII
    for (size_t i = 0; i < total_bytes; ++i) {
      std::string tok;
      if (!ReadNextPpmToken(ifs, tok)) {
        return false;
      }
      int val = 0;
      try {
        val = std::stoi(tok);
      } catch (...) {
        return false;
      }
      val = std::max(0, std::min(val, maxval));
      rgb_out[i] = static_cast<uint8_t>((val * 255) / maxval);
    }
  }

  width_out = w;
  height_out = h;
  return true;
}
#endif  // !EDGE_INFER_ENABLE_OPENCV

}  // namespace

Int8CalibCore::Int8CalibCore(int batch_size, int input_w, int input_h,
                             std::string calib_dir, std::string cache_path,
                             int max_calib_images)
    : batch_size_(std::max(1, batch_size)),
      input_w_(std::max(1, input_w)),
      input_h_(std::max(1, input_h)),
      max_calib_images_(std::max(1, max_calib_images)),
      single_image_floats_(static_cast<size_t>(3) *
                           static_cast<size_t>(input_w_) *
                           static_cast<size_t>(input_h_)),
      batch_bytes_(static_cast<size_t>(batch_size_) * single_image_floats_ *
                   sizeof(float)),
      calib_dir_(std::move(calib_dir)),
      cache_path_(std::move(cache_path)) {
  DiscoverCalibrationImages();

  host_batch_buf_.assign(
      static_cast<size_t>(batch_size_) * single_image_floats_, 0.0f);

  const cudaError_t err = cudaMalloc(&device_input_, batch_bytes_);
  if (err != cudaSuccess) {
    EI_LOG_ERROR("Int8EntropyCalibrator cudaMalloc("
                 << batch_bytes_
                 << " bytes) failed: " << cudaGetErrorString(err));
    device_input_ = nullptr;
  }
}

Int8CalibCore::~Int8CalibCore() noexcept {
  if (device_input_ != nullptr) {
    cudaFree(device_input_);
    device_input_ = nullptr;
  }
}

void Int8CalibCore::DiscoverCalibrationImages() {
  image_paths_.clear();
  size_t skipped_non_ppm = 0;

  if (!calib_dir_.empty()) {
    std::error_code ec;
    if (std::filesystem::exists(calib_dir_, ec) &&
        std::filesystem::is_directory(calib_dir_, ec)) {
      for (const auto& entry :
           std::filesystem::directory_iterator(calib_dir_, ec)) {
        if (!entry.is_regular_file(ec)) {
          continue;
        }
        const auto& path = entry.path();
        if (HasSupportedImageExt(path)) {
          image_paths_.push_back(path.string());
        } else if (HasAnyImageExt(path)) {
          ++skipped_non_ppm;
        }
      }
      std::sort(image_paths_.begin(), image_paths_.end());
      if (image_paths_.size() > static_cast<size_t>(max_calib_images_)) {
        image_paths_.resize(static_cast<size_t>(max_calib_images_));
      }
    } else {
      EI_LOG_WARN("INT8 calibration directory does not exist or is invalid: "
                  << calib_dir_);
    }
  }

  if (image_paths_.empty()) {
    use_synthetic_ = true;
    total_samples_ = static_cast<size_t>(std::max(batch_size_ * 4, 16));
    if (skipped_non_ppm > 0) {
      EI_LOG_WARN("INT8 calibrator found "
                  << skipped_non_ppm
                  << " compressed images in '" << calib_dir_
                  << "' but EDGE_INFER_ENABLE_OPENCV is OFF (only .ppm "
                     "supported without OpenCV); falling back to "
                  << total_samples_
                  << " deterministic synthetic calibration images");
    } else {
      EI_LOG_WARN("INT8 calibrator found no loadable images in '"
                  << calib_dir_ << "'; falling back to " << total_samples_
                  << " deterministic synthetic calibration images");
    }
  } else {
    use_synthetic_ = false;
    total_samples_ = image_paths_.size();
    EI_LOG_INFO("INT8 calibrator discovered " << total_samples_
                                              << " calibration images in '"
                                              << calib_dir_ << "'");
  }
}

bool Int8CalibCore::LoadAndPreprocessSample(size_t sample_idx,
                                                    float* dst_nchw) const {
  if (use_synthetic_ || sample_idx >= image_paths_.size()) {
    SynthesizeAndPreprocessSample(sample_idx, dst_nchw);
    return true;
  }

  const std::string& path = image_paths_[sample_idx];
#ifdef EDGE_INFER_ENABLE_OPENCV
  cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
  if (!img.empty() && img.channels() == 3 && img.depth() == CV_8U) {
    if (!img.isContinuous()) {
      img = img.clone();
    }
    LetterBoxPreprocessCpu(img.data, img.cols, img.rows, dst_nchw, input_w_,
                           input_h_, /*bgr_to_rgb=*/true);
    return true;
  }
  EI_LOG_WARN("INT8 calibrator failed to decode image via OpenCV: " << path
              << "; substituting synthetic calibration sample");
  SynthesizeAndPreprocessSample(sample_idx, dst_nchw);
  return true;
#else
  std::vector<uint8_t> rgb;
  int w = 0;
  int h = 0;
  if (LoadPpmRgb(path, rgb, w, h)) {
    LetterBoxPreprocessCpu(rgb.data(), w, h, dst_nchw, input_w_, input_h_,
                           /*bgr_to_rgb=*/false);
    return true;
  }
  EI_LOG_WARN("INT8 calibrator failed to parse PPM image: " << path
              << "; substituting synthetic calibration sample");
  SynthesizeAndPreprocessSample(sample_idx, dst_nchw);
  return true;
#endif
}

void Int8CalibCore::SynthesizeAndPreprocessSample(
    size_t sample_idx, float* dst_nchw) const {
  // Deterministic multi-frequency synthetic BGR888 frame spanning full [0, 255]
  // dynamic range with edges, boxes, and fine texture for stable entropy stats.
  const int synth_w = input_w_;
  const int synth_h = input_h_;
  std::vector<uint8_t> bgr(
      static_cast<size_t>(synth_w) * static_cast<size_t>(synth_h) * 3U);

  uint32_t state = static_cast<uint32_t>(sample_idx * 2654435761U + 0x9E3779B9U);
  const int box_x0 = static_cast<int>((sample_idx * 73U) %
                                      static_cast<size_t>(std::max(1, synth_w / 2)));
  const int box_y0 = static_cast<int>((sample_idx * 59U) %
                                      static_cast<size_t>(std::max(1, synth_h / 2)));
  const int box_x1 = std::min(synth_w - 1, box_x0 + synth_w / 3);
  const int box_y1 = std::min(synth_h - 1, box_y0 + synth_h / 3);

  for (int y = 0; y < synth_h; ++y) {
    const float fy = static_cast<float>(y) / static_cast<float>(std::max(1, synth_h - 1));
    for (int x = 0; x < synth_w; ++x) {
      const float fx = static_cast<float>(x) / static_cast<float>(std::max(1, synth_w - 1));
      state = state * 1664525U + 1013904223U;
      const uint8_t noise = static_cast<uint8_t>((state >> 24U) & 0x1FU);

      uint8_t b = static_cast<uint8_t>(std::min<int>(
          255, static_cast<int>(fx * 200.0f) + static_cast<int>(noise)));
      uint8_t g = static_cast<uint8_t>(std::min<int>(
          255, static_cast<int>(fy * 200.0f) +
                   static_cast<int>((sample_idx * 17U) % 40U)));
      uint8_t r = static_cast<uint8_t>(std::min<int>(
          255, static_cast<int>(((fx + fy) * 0.5f) * 210.0f) +
                   static_cast<int>(noise)));

      if (x >= box_x0 && x <= box_x1 && y >= box_y0 && y <= box_y1) {
        b = static_cast<uint8_t>(255U - b);
        g = static_cast<uint8_t>((g + 96U) & 0xFFU);
        r = static_cast<uint8_t>(255U - r);
      }

      const size_t offset =
          (static_cast<size_t>(y) * static_cast<size_t>(synth_w) +
           static_cast<size_t>(x)) *
          3U;
      bgr[offset] = b;
      bgr[offset + 1] = g;
      bgr[offset + 2] = r;
    }
  }

  LetterBoxPreprocessCpu(bgr.data(), synth_w, synth_h, dst_nchw, input_w_,
                         input_h_, /*bgr_to_rgb=*/true);
}

int32_t Int8CalibCore::getBatchSize() const noexcept {
  return batch_size_;
}

bool Int8CalibCore::getBatch(void* bindings[], const char* names[],
                                     int32_t nbBindings) noexcept {
  (void)names;
  if (nbBindings < 1 || bindings == nullptr || device_input_ == nullptr) {
    return false;
  }

  const size_t start_idx = batch_idx_ * static_cast<size_t>(batch_size_);
  if (total_samples_ == 0 || start_idx >= total_samples_) {
    return false;
  }

  try {
    for (int b = 0; b < batch_size_; ++b) {
      const size_t sample_idx =
          (start_idx + static_cast<size_t>(b)) % total_samples_;
      float* dst = host_batch_buf_.data() +
                   static_cast<size_t>(b) * single_image_floats_;
      LoadAndPreprocessSample(sample_idx, dst);
    }

    const cudaError_t err = cudaMemcpy(device_input_, host_batch_buf_.data(),
                                       batch_bytes_, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      EI_LOG_ERROR("Int8EntropyCalibrator cudaMemcpy H2D failed: "
                   << cudaGetErrorString(err));
      return false;
    }

    bindings[0] = device_input_;
    ++batch_idx_;
    return true;
  } catch (...) {
    return false;
  }
}

const void* Int8CalibCore::readCalibrationCache(
    size_t& length) noexcept {
  calib_cache_.clear();
  length = 0;

  if (cache_path_.empty()) {
    return nullptr;
  }

  try {
    std::ifstream ifs(cache_path_, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
      return nullptr;
    }
    const std::streampos file_size = ifs.tellg();
    if (file_size <= 0) {
      return nullptr;
    }
    calib_cache_.resize(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    ifs.read(calib_cache_.data(), static_cast<std::streamsize>(file_size));
    if (static_cast<size_t>(ifs.gcount()) != calib_cache_.size()) {
      calib_cache_.clear();
      return nullptr;
    }
    length = calib_cache_.size();
    EI_LOG_INFO("Loaded INT8 calibration cache from " << cache_path_ << " ("
                                                      << length << " bytes)");
    return calib_cache_.data();
  } catch (...) {
    calib_cache_.clear();
    length = 0;
    return nullptr;
  }
}

void Int8CalibCore::writeCalibrationCache(const void* cache,
                                                  size_t length) noexcept {
  if (cache_path_.empty() || cache == nullptr || length == 0) {
    return;
  }

  try {
    const std::filesystem::path p(cache_path_);
    if (p.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(cache_path_, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
      EI_LOG_WARN("Failed to open INT8 calibration cache for writing: "
                  << cache_path_);
      return;
    }
    ofs.write(static_cast<const char*>(cache),
              static_cast<std::streamsize>(length));
    ofs.flush();
    EI_LOG_INFO("Saved INT8 calibration cache to " << cache_path_ << " ("
                                                   << length << " bytes)");
  } catch (...) {
    // noexcept contract: never propagate exceptions into TensorRT runtime.
  }
}

}  // namespace edge_infer

#endif  // EDGE_INFER_ENABLE_TRT
