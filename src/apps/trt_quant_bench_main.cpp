#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef EDGE_INFER_ENABLE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

#include "edge_infer/infer_backend.hpp"
#include "edge_infer/logger.hpp"
#include "edge_infer/types.hpp"
#include "edge_infer/yolo_postprocess.hpp"

namespace {

using namespace edge_infer;
using SteadyClock = std::chrono::steady_clock;

double ElapsedMs(SteadyClock::time_point start, SteadyClock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

std::vector<std::string> SplitCsv(const std::string& csv) {
  std::vector<std::string> items;
  std::stringstream ss(csv);
  std::string token;
  while (std::getline(ss, token, ',')) {
    size_t start = 0;
    while (start < token.size() &&
           std::isspace(static_cast<unsigned char>(token[start]))) {
      ++start;
    }
    size_t end = token.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(token[end - 1]))) {
      --end;
    }
    if (end > start) {
      items.push_back(token.substr(start, end - start));
    }
  }
  return items;
}

std::string JoinCsv(const std::vector<std::string>& items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += ",";
    out += items[i];
  }
  return out;
}

std::string JoinIntCsv(const std::vector<int>& items) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i > 0) out += ",";
    out += std::to_string(items[i]);
  }
  return out;
}

struct CliOptions {
  std::string backend_name = "mock";
  std::string precision_name = "fp16";
  bool precision_explicit = false;
  std::string model_path;
  std::string engine_cache_path;
  std::string engine_cache_prefix;
  std::string calib_dir;
  std::string calib_cache_path;
  std::string images_dir;
  std::vector<std::string> fp16_layers;
  std::vector<int> batch_sizes;
  int input_w = 640;
  int input_h = 640;
  int max_batch = 1;
  int num_classes = 80;
  int num_keypoints = 0;
  float conf_threshold = 0.25f;
  float nms_threshold = 0.45f;
  int iters = 100;
  int warmup = 10;
  int intra_threads = 4;
  int device_id = 0;
  int mock_latency_us = 1500;
  bool use_gpu = true;
  bool use_cuda_postprocess = true;
  bool int8_use_minmax = false;
  bool compare_precisions = false;
  bool show_help = false;
};

struct TestImage {
  std::string name;
  int width = 0;
  int height = 0;
  PixelFormat format = PixelFormat::kBgr888;
  std::vector<uint8_t> data;
};

struct BenchSummary {
  std::string backend_label;
  std::string precision_label;
  bool ok = false;
  std::string error;

  double mean_preproc_ms = 0.0;
  double mean_infer_ms = 0.0;
  double mean_postproc_ms = 0.0;
  double mean_total_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double qps = 0.0;
  size_t total_detections = 0;

  bool has_drift = false;
  QuantEvalMetrics drift{};
};

struct BenchCaseSpec {
  PrecisionMode precision = PrecisionMode::kFp16;
  std::string precision_label;
  std::vector<std::string> fp16_fallback_patterns;
  std::string engine_cache_path;
  std::string calib_cache_override;
  bool int8_use_minmax = false;
  int mock_latency_divisor = 1;
};

struct BatchBenchRow {
  std::string backend_label;
  int batch_size = 1;
  bool ok = false;
  std::string error;

  double mean_preproc_ms = 0.0;
  double mean_infer_ms = 0.0;
  double mean_postproc_ms = 0.0;
  double mean_batch_total_ms = 0.0;
  double per_frame_ms = 0.0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double qps = 0.0;
};

const char* PrecisionLabel(PrecisionMode p) {
  switch (p) {
    case PrecisionMode::kFp32:
      return "FP32";
    case PrecisionMode::kFp16:
      return "FP16";
    case PrecisionMode::kInt8:
      return "INT8";
  }
  return "UNKNOWN";
}

bool IsBackendAvailable(BackendType type) {
  switch (type) {
    case BackendType::kMock:
      return true;
    case BackendType::kOnnxRuntime:
#ifdef EDGE_INFER_ENABLE_ORT
      return true;
#else
      return false;
#endif
    case BackendType::kTensorRT:
#ifdef EDGE_INFER_ENABLE_TRT
      return true;
#else
      return false;
#endif
  }
  return false;
}

void PrintCapabilities() {
  std::cout << "Compiled capabilities:\n"
            << "  - mock backend       : ON\n"
            << "  - onnxruntime backend: "
#ifdef EDGE_INFER_ENABLE_ORT
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "  - tensorrt backend   : "
#ifdef EDGE_INFER_ENABLE_TRT
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "  - cuda preprocess    : "
#ifdef EDGE_INFER_ENABLE_CUDA
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "  - opencv image I/O   : "
#ifdef EDGE_INFER_ENABLE_OPENCV
            << "ON\n"
#else
            << "OFF\n"
#endif
            << "\n";
}

void PrintUsage(const char* argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n\n"
      << "Options:\n"
      << "  --backend <mock|ort|trt>       Inference backend (default: mock)\n"
      << "  --precision <fp32|fp16|int8>   Precision mode for single run "
         "(default: fp16, or fp32 for ort)\n"
      << "  --model <path>                 Model path (.onnx or .engine)\n"
      << "  --engine-cache <path>          TensorRT .engine cache path (single "
         "run)\n"
      << "  --engine-cache-prefix <prefix> Engine cache prefix for "
         "--compare-precisions\n"
      << "  --calib-dir <dir>              INT8 PTQ calibration image "
         "directory\n"
      << "  --calib-cache <path>           INT8 calibration table cache file\n"
      << "  --fp16-layers <csv>            Comma-separated TRT layer name "
         "patterns pinned to FP16 in INT8 mode\n"
      << "  --cpu-postproc                 Disable fused CUDA postprocess "
         "kernel (use CPU decode)\n"
      << "  --max-batch <int>              Max batch size for dynamic engine "
         "(default: 1)\n"
      << "  --batch-sizes <csv>            Run batch throughput/latency sweep "
         "(e.g. 1,2,4,8)\n"
      << "  --images-dir <dir>             Test image directory (optional; "
         "synthesizes if omitted)\n"
      << "  --input-w <int>                Network input width (default: 640)\n"
      << "  --input-h <int>                Network input height (default: 640)\n"
      << "  --num-classes <int>            YOLO class count (default: 80)\n"
      << "  --num-keypoints <int>          YOLO keypoint count (default: 0)\n"
      << "  --conf <float>                 Confidence threshold (default: "
         "0.25)\n"
      << "  --nms <float>                  NMS IoU threshold (default: 0.45)\n"
      << "  --iters <int>                  Benchmark iterations (default: 100)\n"
      << "  --warmup <int>                 Warmup iterations (default: 10)\n"
      << "  --threads <int>                ORT intra-op threads (default: 4)\n"
      << "  --device-id <int>              GPU device ID (default: 0)\n"
      << "  --cpu                          Disable GPU EP for ORT\n"
      << "  --mock-latency-us <int>        Simulated mock latency in us "
         "(default: 1500)\n"
      << "  --compare-precisions           Benchmark FP32 vs FP16 vs INT8 "
         "(+ INT8+FP16 for TRT) & drift\n"
      << "  -h, --help                     Show this help message\n\n";
  PrintCapabilities();
}

bool ParseArgs(int argc, char** argv, CliOptions& opt) {
  auto need_val = [&](int& idx, const std::string& flag,
                      std::string& out) -> bool {
    if (idx + 1 >= argc) {
      std::cerr << "Error: missing value for " << flag << "\n";
      return false;
    }
    out = argv[++idx];
    return true;
  };

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      std::string val;
      if (arg == "-h" || arg == "--help") {
        opt.show_help = true;
        return true;
      } else if (arg == "--backend") {
        if (!need_val(i, arg, opt.backend_name)) return false;
      } else if (arg == "--precision") {
        if (!need_val(i, arg, opt.precision_name)) return false;
        opt.precision_explicit = true;
      } else if (arg == "--model") {
        if (!need_val(i, arg, opt.model_path)) return false;
      } else if (arg == "--engine-cache") {
        if (!need_val(i, arg, opt.engine_cache_path)) return false;
      } else if (arg == "--engine-cache-prefix") {
        if (!need_val(i, arg, opt.engine_cache_prefix)) return false;
      } else if (arg == "--calib-dir") {
        if (!need_val(i, arg, opt.calib_dir)) return false;
      } else if (arg == "--calib-cache") {
        if (!need_val(i, arg, opt.calib_cache_path)) return false;
      } else if (arg == "--fp16-layers") {
        if (!need_val(i, arg, val)) return false;
        opt.fp16_layers = SplitCsv(val);
      } else if (arg == "--cpu-postproc") {
        opt.use_cuda_postprocess = false;
      } else if (arg == "--int8-minmax") {
        opt.int8_use_minmax = true;
      } else if (arg == "--max-batch") {
        if (!need_val(i, arg, val)) return false;
        opt.max_batch = std::stoi(val);
      } else if (arg == "--batch-sizes") {
        if (!need_val(i, arg, val)) return false;
        opt.batch_sizes.clear();
        for (const auto& tok : SplitCsv(val)) {
          const int b = std::stoi(tok);
          if (b <= 0) {
            std::cerr << "Error: --batch-sizes values must be positive ints\n";
            return false;
          }
          opt.batch_sizes.push_back(b);
        }
        if (opt.batch_sizes.empty()) {
          std::cerr << "Error: --batch-sizes requires at least one batch size\n";
          return false;
        }
      } else if (arg == "--images-dir") {
        if (!need_val(i, arg, opt.images_dir)) return false;
      } else if (arg == "--input-w") {
        if (!need_val(i, arg, val)) return false;
        opt.input_w = std::stoi(val);
      } else if (arg == "--input-h") {
        if (!need_val(i, arg, val)) return false;
        opt.input_h = std::stoi(val);
      } else if (arg == "--num-classes") {
        if (!need_val(i, arg, val)) return false;
        opt.num_classes = std::stoi(val);
      } else if (arg == "--num-keypoints") {
        if (!need_val(i, arg, val)) return false;
        opt.num_keypoints = std::stoi(val);
      } else if (arg == "--conf") {
        if (!need_val(i, arg, val)) return false;
        opt.conf_threshold = std::stof(val);
      } else if (arg == "--nms") {
        if (!need_val(i, arg, val)) return false;
        opt.nms_threshold = std::stof(val);
      } else if (arg == "--iters") {
        if (!need_val(i, arg, val)) return false;
        opt.iters = std::stoi(val);
      } else if (arg == "--warmup") {
        if (!need_val(i, arg, val)) return false;
        opt.warmup = std::stoi(val);
      } else if (arg == "--threads") {
        if (!need_val(i, arg, val)) return false;
        opt.intra_threads = std::stoi(val);
      } else if (arg == "--device-id") {
        if (!need_val(i, arg, val)) return false;
        opt.device_id = std::stoi(val);
      } else if (arg == "--mock-latency-us") {
        if (!need_val(i, arg, val)) return false;
        opt.mock_latency_us = std::stoi(val);
      } else if (arg == "--cpu") {
        opt.use_gpu = false;
      } else if (arg == "--compare-precisions") {
        opt.compare_precisions = true;
      } else {
        std::cerr << "Error: unknown argument '" << arg << "'\n";
        return false;
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "Error: invalid numeric argument (" << ex.what() << ")\n";
    return false;
  }

  if (opt.iters <= 0 || opt.warmup < 0 || opt.input_w <= 0 ||
      opt.input_h <= 0 || opt.max_batch <= 0) {
    std::cerr << "Error: invalid numeric parameters "
                 "(iters/warmup/input dims/max-batch)\n";
    return false;
  }
  return true;
}

std::string ToLowerCopy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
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

bool LoadPpmImage(const std::string& path, TestImage& out) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return false;
  }
  std::string magic, w_s, h_s, mv_s;
  if (!ReadNextPpmToken(ifs, magic) || !ReadNextPpmToken(ifs, w_s) ||
      !ReadNextPpmToken(ifs, h_s) || !ReadNextPpmToken(ifs, mv_s)) {
    return false;
  }
  if (magic != "P6" && magic != "P3") {
    return false;
  }
  int w = 0;
  int h = 0;
  int maxval = 0;
  try {
    w = std::stoi(w_s);
    h = std::stoi(h_s);
    maxval = std::stoi(mv_s);
  } catch (...) {
    return false;
  }
  if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || maxval <= 0 ||
      maxval > 255) {
    return false;
  }

  const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3U;
  out.data.resize(bytes);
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

    ifs.read(reinterpret_cast<char*>(out.data.data()),
             static_cast<std::streamsize>(bytes));
    if (static_cast<size_t>(ifs.gcount()) != bytes) {
      return false;
    }
    if (maxval != 255) {
      for (uint8_t& px : out.data) {
        px = static_cast<uint8_t>((static_cast<uint32_t>(px) * 255U) /
                                  static_cast<uint32_t>(maxval));
      }
    }
  } else {
    for (size_t i = 0; i < bytes; ++i) {
      std::string tok;
      if (!ReadNextPpmToken(ifs, tok)) {
        return false;
      }
      int parsed = 0;
      try {
        parsed = std::stoi(tok);
      } catch (...) {
        return false;
      }
      const int v = std::max(0, std::min(parsed, maxval));
      out.data[i] = static_cast<uint8_t>((v * 255) / maxval);
    }
  }

  out.width = w;
  out.height = h;
  out.format = PixelFormat::kRgb888;
  out.name = std::filesystem::path(path).filename().string();
  return true;
}
#endif  // !EDGE_INFER_ENABLE_OPENCV

std::vector<TestImage> LoadOrSynthesizeTestImages(const std::string& images_dir,
                                                  int fallback_w,
                                                  int fallback_h) {
  std::vector<TestImage> images;

  if (!images_dir.empty()) {
    std::error_code ec;
    if (std::filesystem::exists(images_dir, ec) &&
        std::filesystem::is_directory(images_dir, ec)) {
      std::vector<std::filesystem::path> paths;
      for (const auto& entry :
           std::filesystem::directory_iterator(images_dir, ec)) {
        if (!entry.is_regular_file(ec)) {
          continue;
        }
        const std::string ext = ToLowerCopy(entry.path().extension().string());
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
            ext == ".ppm") {
          paths.push_back(entry.path());
        }
      }
      std::sort(paths.begin(), paths.end());

      for (const auto& p : paths) {
#ifdef EDGE_INFER_ENABLE_OPENCV
        cv::Mat img = cv::imread(p.string(), cv::IMREAD_COLOR);
        if (!img.empty() && img.channels() == 3 && img.depth() == CV_8U) {
          if (!img.isContinuous()) {
            img = img.clone();
          }
          TestImage item;
          item.name = p.filename().string();
          item.width = img.cols;
          item.height = img.rows;
          item.format = PixelFormat::kBgr888;
          const size_t nbytes = static_cast<size_t>(img.cols) *
                                static_cast<size_t>(img.rows) * 3U;
          item.data.assign(img.data, img.data + nbytes);
          images.push_back(std::move(item));
        }
#else
        if (ToLowerCopy(p.extension().string()) == ".ppm") {
          TestImage item;
          if (LoadPpmImage(p.string(), item)) {
            images.push_back(std::move(item));
          }
        }
#endif
      }
    } else {
      EI_LOG_WARN("Test images directory does not exist: " << images_dir);
    }
  }

  if (images.empty()) {
    // Synthesize 8 deterministic 16:9 test frames so LetterBox scaling is
    // exercised identically across backends even without external image files.
    constexpr size_t kNumSynth = 8;
    const int w = std::max(fallback_w, 640);
    const int h = std::max(static_cast<int>(std::round(w * 9.0 / 16.0)),
                           std::min(fallback_h, 360));
    images.reserve(kNumSynth);
    for (size_t idx = 0; idx < kNumSynth; ++idx) {
      TestImage item;
      item.name = "synthetic_" + std::to_string(idx);
      item.width = w;
      item.height = h;
      item.format = PixelFormat::kBgr888;
      item.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3U);

      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const size_t off =
              (static_cast<size_t>(y) * static_cast<size_t>(w) +
               static_cast<size_t>(x)) *
              3U;
          item.data[off] =
              static_cast<uint8_t>((x * 255) / std::max(1, w - 1));
          item.data[off + 1] =
              static_cast<uint8_t>((y * 255) / std::max(1, h - 1));
          item.data[off + 2] =
              static_cast<uint8_t>(((x + y + static_cast<int>(idx) * 37) % 256));
        }
      }
      images.push_back(std::move(item));
    }
    EI_LOG_INFO("Using " << images.size() << " deterministic synthetic " << w
                         << "x" << h << " test frames");
  } else {
    EI_LOG_INFO("Loaded " << images.size() << " test images from '"
                          << images_dir << "'");
  }

  return images;
}

double ComputePercentile(const std::vector<double>& sorted_vals, double pct) {
  if (sorted_vals.empty()) {
    return 0.0;
  }
  const double rank = (pct / 100.0) * static_cast<double>(sorted_vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(rank));
  const size_t hi = std::min(sorted_vals.size() - 1, lo + 1);
  const double frac = rank - static_cast<double>(lo);
  return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

double ComputeMean(const std::vector<double>& vals) {
  if (vals.empty()) {
    return 0.0;
  }
  const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
  return sum / static_cast<double>(vals.size());
}

BenchSummary RunBenchmarkCase(const CliOptions& opt, BackendType backend_type,
                              const BenchCaseSpec& spec,
                              const std::vector<TestImage>& images,
                              bool collect_preds,
                              std::vector<std::vector<Detection>>& out_preds) {
  BenchSummary summary;
  summary.precision_label = spec.precision_label.empty()
                                ? PrecisionLabel(spec.precision)
                                : spec.precision_label;

  BackendConfig cfg;
  cfg.type = backend_type;
  cfg.model_path = opt.model_path;
  cfg.engine_cache_path = spec.engine_cache_path;
  cfg.calib_dir = opt.calib_dir;
  cfg.calib_cache_path = spec.calib_cache_override.empty()
                             ? opt.calib_cache_path
                             : spec.calib_cache_override;
  cfg.precision = spec.precision;
  cfg.input_w = opt.input_w;
  cfg.input_h = opt.input_h;
  cfg.max_batch = opt.max_batch;
  cfg.intra_threads = opt.intra_threads;
  cfg.device_id = opt.device_id;
  cfg.use_gpu = opt.use_gpu;
  cfg.mock_latency_us = opt.mock_latency_us;
  cfg.fp16_fallback_patterns = spec.fp16_fallback_patterns;
  cfg.int8_use_minmax = spec.int8_use_minmax;
  cfg.use_cuda_postprocess = opt.use_cuda_postprocess;
  cfg.post_cfg.num_classes = opt.num_classes;
  cfg.post_cfg.num_keypoints = opt.num_keypoints;
  cfg.post_cfg.conf_threshold = opt.conf_threshold;
  cfg.post_cfg.nms_threshold = opt.nms_threshold;

  // In mock comparison mode, adjust simulated latency deterministically per
  // precision so the end-to-end table and speedup ratios can be exercised
  // without a GPU.
  if (backend_type == BackendType::kMock && opt.compare_precisions) {
    if (opt.mock_latency_us > 0) {
      cfg.mock_latency_us =
          std::max(100, opt.mock_latency_us / std::max(1, spec.mock_latency_divisor));
    } else {
      cfg.mock_latency_us = 0;
    }
  }

  std::unique_ptr<IInferBackend> backend = CreateBackend(backend_type);
  if (!backend) {
    summary.backend_label = opt.backend_name;
    summary.error = "CreateBackend returned nullptr (backend unavailable)";
    return summary;
  }

  StatusCode st = backend->Init(cfg);
  if (st != StatusCode::kOk) {
    summary.backend_label = backend->Name();
    summary.error =
        std::string("Init failed: ") + StatusCodeToString(st);
    backend->Release();
    return summary;
  }
  summary.backend_label = backend->Name();

  st = backend->Warmup(opt.warmup);
  if (st != StatusCode::kOk) {
    summary.error =
        std::string("Warmup failed: ") + StatusCodeToString(st);
    backend->Release();
    return summary;
  }

  // Pass 1: Collect deterministic per-image predictions for drift evaluation.
  out_preds.clear();
  if (collect_preds) {
    out_preds.reserve(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
      InferRequest req;
      req.seq_id = static_cast<uint64_t>(i + 1);
      req.width = images[i].width;
      req.height = images[i].height;
      req.channels = 3;
      req.format = images[i].format;
      req.owned_payload = images[i].data;

      InferResult res;
      st = backend->Infer(req, res);
      if (st != StatusCode::kOk) {
        summary.error = std::string("Eval Infer failed: ") + res.error_msg;
        backend->Release();
        return summary;
      }
      summary.total_detections += res.detections.size();
      out_preds.push_back(std::move(res.detections));
    }
  }

  // Pass 2: Timed latency benchmark iterations.
  std::vector<double> preproc_ms;
  std::vector<double> infer_ms;
  std::vector<double> postproc_ms;
  std::vector<double> total_ms;
  preproc_ms.reserve(static_cast<size_t>(opt.iters));
  infer_ms.reserve(static_cast<size_t>(opt.iters));
  postproc_ms.reserve(static_cast<size_t>(opt.iters));
  total_ms.reserve(static_cast<size_t>(opt.iters));

  // Pre-build requests to avoid per-iteration image copy overhead in the loop.
  std::vector<InferRequest> requests;
  requests.reserve(images.size());
  for (size_t i = 0; i < images.size(); ++i) {
    InferRequest req;
    req.width = images[i].width;
    req.height = images[i].height;
    req.channels = 3;
    req.format = images[i].format;
    req.owned_payload = images[i].data;
    requests.push_back(std::move(req));
  }

  for (int it = 0; it < opt.iters; ++it) {
    InferRequest& req = requests[static_cast<size_t>(it) % requests.size()];
    req.seq_id = static_cast<uint64_t>(it + 1);
    InferResult res;
    st = backend->Infer(req, res);
    if (st != StatusCode::kOk) {
      summary.error = std::string("Benchmark Infer failed: ") + res.error_msg;
      backend->Release();
      return summary;
    }
    preproc_ms.push_back(res.preproc_ms);
    infer_ms.push_back(res.infer_ms);
    postproc_ms.push_back(res.postproc_ms);
    total_ms.push_back(res.total_ms);
    if (!collect_preds) {
      summary.total_detections += res.detections.size();
    }
  }

  backend->Release();

  std::vector<double> sorted_total = total_ms;
  std::sort(sorted_total.begin(), sorted_total.end());

  summary.mean_preproc_ms = ComputeMean(preproc_ms);
  summary.mean_infer_ms = ComputeMean(infer_ms);
  summary.mean_postproc_ms = ComputeMean(postproc_ms);
  summary.mean_total_ms = ComputeMean(total_ms);
  summary.p50_ms = ComputePercentile(sorted_total, 50.0);
  summary.p95_ms = ComputePercentile(sorted_total, 95.0);
  summary.p99_ms = ComputePercentile(sorted_total, 99.0);
  summary.qps = (summary.mean_total_ms > 0.0)
                    ? (1000.0 / summary.mean_total_ms)
                    : 0.0;
  summary.ok = true;
  return summary;
}

std::string FormatFixed(double val, int prec) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << val;
  return oss.str();
}

std::vector<BatchBenchRow> RunBatchSweep(const CliOptions& opt,
                                         BackendType backend_type,
                                         PrecisionMode precision,
                                         const std::vector<TestImage>& images) {
  std::vector<BatchBenchRow> rows;
  rows.reserve(opt.batch_sizes.size());

  const int max_sweep_b =
      *std::max_element(opt.batch_sizes.begin(), opt.batch_sizes.end());

  BackendConfig cfg;
  cfg.type = backend_type;
  cfg.model_path = opt.model_path;
  cfg.engine_cache_path = opt.engine_cache_path;
  cfg.calib_dir = opt.calib_dir;
  cfg.calib_cache_path = opt.calib_cache_path;
  cfg.precision = precision;
  cfg.input_w = opt.input_w;
  cfg.input_h = opt.input_h;
  cfg.max_batch = std::max(opt.max_batch, max_sweep_b);
  cfg.intra_threads = opt.intra_threads;
  cfg.device_id = opt.device_id;
  cfg.use_gpu = opt.use_gpu;
  cfg.mock_latency_us = opt.mock_latency_us;
  cfg.fp16_fallback_patterns = opt.fp16_layers;
  cfg.use_cuda_postprocess = opt.use_cuda_postprocess;
  cfg.post_cfg.num_classes = opt.num_classes;
  cfg.post_cfg.num_keypoints = opt.num_keypoints;
  cfg.post_cfg.conf_threshold = opt.conf_threshold;
  cfg.post_cfg.nms_threshold = opt.nms_threshold;

  std::unique_ptr<IInferBackend> backend = CreateBackend(backend_type);
  if (!backend) {
    for (int b : opt.batch_sizes) {
      BatchBenchRow row;
      row.backend_label = opt.backend_name;
      row.batch_size = b;
      row.error = "CreateBackend returned nullptr (backend unavailable)";
      rows.push_back(std::move(row));
    }
    return rows;
  }

  StatusCode st = backend->Init(cfg);
  if (st != StatusCode::kOk) {
    const std::string label = backend->Name();
    backend->Release();
    for (int b : opt.batch_sizes) {
      BatchBenchRow row;
      row.backend_label = label;
      row.batch_size = b;
      row.error = std::string("Init failed: ") + StatusCodeToString(st);
      rows.push_back(std::move(row));
    }
    return rows;
  }

  const std::string backend_label = backend->Name();
  const int supported_max_b = std::max(1, backend->MaxSupportedBatch());
  if (max_sweep_b > supported_max_b) {
    EI_LOG_WARN("Requested max batch size " << max_sweep_b
                << " exceeds backend MaxSupportedBatch=" << supported_max_b
                << "; larger batches will be chunked internally");
  }

  st = backend->Warmup(opt.warmup);
  if (st != StatusCode::kOk) {
    backend->Release();
    for (int b : opt.batch_sizes) {
      BatchBenchRow row;
      row.backend_label = backend_label;
      row.batch_size = b;
      row.error = std::string("Warmup failed: ") + StatusCodeToString(st);
      rows.push_back(std::move(row));
    }
    return rows;
  }

  // Pre-build requests once so pixel copies are excluded from timed loops.
  std::vector<InferRequest> base_requests;
  base_requests.reserve(images.size());
  for (size_t i = 0; i < images.size(); ++i) {
    InferRequest req;
    req.seq_id = static_cast<uint64_t>(i + 1);
    req.width = images[i].width;
    req.height = images[i].height;
    req.channels = 3;
    req.format = images[i].format;
    req.owned_payload = images[i].data;
    base_requests.push_back(std::move(req));
  }

  for (const int batch_sz : opt.batch_sizes) {
    BatchBenchRow row;
    row.backend_label = backend_label;
    row.batch_size = batch_sz;

    std::vector<const InferRequest*> batch_ptrs(static_cast<size_t>(batch_sz),
                                                nullptr);
    std::vector<InferResult> batch_results;

    // Brief per-batch-size warmup so dynamic-shape tactics are resident.
    const int per_b_warmup = std::min(opt.warmup, 3);
    bool batch_ok = true;
    for (int w = 0; w < per_b_warmup; ++w) {
      for (int b = 0; b < batch_sz; ++b) {
        const size_t img_idx =
            (static_cast<size_t>(w) * static_cast<size_t>(batch_sz) +
             static_cast<size_t>(b)) %
            base_requests.size();
        batch_ptrs[static_cast<size_t>(b)] = &base_requests[img_idx];
      }
      st = backend->InferBatch(batch_ptrs, batch_results);
      if (st != StatusCode::kOk) {
        row.error =
            std::string("Batch warmup failed: ") + StatusCodeToString(st);
        batch_ok = false;
        break;
      }
    }
    if (!batch_ok) {
      rows.push_back(std::move(row));
      continue;
    }

    std::vector<double> preproc_ms;
    std::vector<double> infer_ms;
    std::vector<double> postproc_ms;
    std::vector<double> batch_total_ms;
    preproc_ms.reserve(static_cast<size_t>(opt.iters));
    infer_ms.reserve(static_cast<size_t>(opt.iters));
    postproc_ms.reserve(static_cast<size_t>(opt.iters));
    batch_total_ms.reserve(static_cast<size_t>(opt.iters));

    for (int it = 0; it < opt.iters; ++it) {
      for (int b = 0; b < batch_sz; ++b) {
        const size_t img_idx =
            (static_cast<size_t>(it) * static_cast<size_t>(batch_sz) +
             static_cast<size_t>(b)) %
            base_requests.size();
        batch_ptrs[static_cast<size_t>(b)] = &base_requests[img_idx];
      }

      const auto t0 = SteadyClock::now();
      st = backend->InferBatch(batch_ptrs, batch_results);
      const auto t1 = SteadyClock::now();

      if (st != StatusCode::kOk ||
          batch_results.size() != static_cast<size_t>(batch_sz)) {
        row.error = std::string("InferBatch failed: ") + StatusCodeToString(st);
        batch_ok = false;
        break;
      }
      bool all_items_ok = true;
      for (const auto& r : batch_results) {
        if (r.status != StatusCode::kOk) {
          row.error = std::string("InferBatch item failed: ") + r.error_msg;
          all_items_ok = false;
          break;
        }
      }
      if (!all_items_ok) {
        batch_ok = false;
        break;
      }

      double sum_pre = 0.0;
      double sum_inf = 0.0;
      double sum_post = 0.0;
      for (int b = 0; b < batch_sz; b += supported_max_b) {
        sum_pre += batch_results[static_cast<size_t>(b)].preproc_ms;
        sum_inf += batch_results[static_cast<size_t>(b)].infer_ms;
        sum_post += batch_results[static_cast<size_t>(b)].postproc_ms;
      }

      preproc_ms.push_back(sum_pre);
      infer_ms.push_back(sum_inf);
      postproc_ms.push_back(sum_post);
      batch_total_ms.push_back(ElapsedMs(t0, t1));
    }

    if (!batch_ok) {
      rows.push_back(std::move(row));
      continue;
    }

    std::vector<double> sorted_total = batch_total_ms;
    std::sort(sorted_total.begin(), sorted_total.end());

    row.mean_preproc_ms = ComputeMean(preproc_ms);
    row.mean_infer_ms = ComputeMean(infer_ms);
    row.mean_postproc_ms = ComputeMean(postproc_ms);
    row.mean_batch_total_ms = ComputeMean(batch_total_ms);
    row.per_frame_ms =
        row.mean_batch_total_ms / static_cast<double>(batch_sz);
    row.p50_ms = ComputePercentile(sorted_total, 50.0);
    row.p99_ms = ComputePercentile(sorted_total, 99.0);
    row.qps = (row.mean_batch_total_ms > 0.0)
                  ? (static_cast<double>(batch_sz) * 1000.0 /
                     row.mean_batch_total_ms)
                  : 0.0;
    row.ok = true;
    rows.push_back(std::move(row));
  }

  backend->Release();
  return rows;
}

void PrintBatchMarkdownTable(const std::vector<BatchBenchRow>& rows) {
  std::cout << "\n";
  double ref_qps = 0.0;
  if (!rows.empty() && rows.front().ok && rows.front().qps > 0.0) {
    ref_qps = rows.front().qps;
  }

  std::cout
      << "| Backend | Batch | Preproc (ms) | Infer (ms) | Postproc (ms) | "
         "Batch Total (ms) | Per-Frame (ms) | P50 (ms) | P99 (ms) | QPS | "
         "Speedup |\n"
      << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
         ":---: | :---: | :---: |\n";

  for (const auto& r : rows) {
    if (!r.ok) {
      std::cout << "| " << r.backend_label << " | " << r.batch_size
                << " | FAILED (" << r.error
                << ") | - | - | - | - | - | - | - | - |\n";
      continue;
    }
    const double speedup = (ref_qps > 0.0) ? (r.qps / ref_qps) : 1.0;
    std::cout << "| " << r.backend_label << " | " << r.batch_size << " | "
              << FormatFixed(r.mean_preproc_ms, 3) << " | "
              << FormatFixed(r.mean_infer_ms, 3) << " | "
              << FormatFixed(r.mean_postproc_ms, 3) << " | "
              << FormatFixed(r.mean_batch_total_ms, 3) << " | "
              << FormatFixed(r.per_frame_ms, 3) << " | "
              << FormatFixed(r.p50_ms, 3) << " | " << FormatFixed(r.p99_ms, 3)
              << " | " << FormatFixed(r.qps, 1) << " | "
              << FormatFixed(speedup, 2) << "x |\n";
  }
  std::cout << "\n";
}

void PrintMarkdownTable(const std::vector<BenchSummary>& rows,
                        bool compare_mode) {
  std::cout << "\n";
  if (compare_mode) {
    double ref_mean_ms = 0.0;
    if (!rows.empty() && rows.front().ok && rows.front().mean_total_ms > 0.0) {
      ref_mean_ms = rows.front().mean_total_ms;
    }

    std::cout
        << "| Backend | Precision | Preproc (ms) | Infer (ms) | Postproc (ms) "
           "| Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | QPS | Speedup | "
           "Match Rate | Mean IoU | Score MAE | Kpt L2 (px) |\n"
        << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
           ":---: | :---: | :---: | :---: | :---: | :---: | :---: |\n";

    for (const auto& r : rows) {
      if (!r.ok) {
        std::cout << "| " << r.backend_label << " | " << r.precision_label
                  << " | FAILED (" << r.error
                  << ") | - | - | - | - | - | - | - | - | - | - | - | - |\n";
        continue;
      }
      const double speedup = (ref_mean_ms > 0.0 && r.mean_total_ms > 0.0)
                                 ? (ref_mean_ms / r.mean_total_ms)
                                 : 1.0;
      const std::string match_str =
          r.has_drift ? (FormatFixed(r.drift.match_rate * 100.0, 2) + "%")
                      : "-";
      const std::string iou_str =
          r.has_drift ? FormatFixed(r.drift.mean_iou, 4) : "-";
      const std::string mae_str =
          r.has_drift ? FormatFixed(r.drift.score_mae, 4) : "-";
      const std::string kpt_str =
          r.has_drift ? FormatFixed(r.drift.keypoint_l2_px, 2) : "-";

      std::cout << "| " << r.backend_label << " | " << r.precision_label
                << " | " << FormatFixed(r.mean_preproc_ms, 3) << " | "
                << FormatFixed(r.mean_infer_ms, 3) << " | "
                << FormatFixed(r.mean_postproc_ms, 3) << " | "
                << FormatFixed(r.mean_total_ms, 3) << " | "
                << FormatFixed(r.p50_ms, 3) << " | "
                << FormatFixed(r.p95_ms, 3) << " | "
                << FormatFixed(r.p99_ms, 3) << " | " << FormatFixed(r.qps, 1)
                << " | " << FormatFixed(speedup, 2) << "x | " << match_str
                << " | " << iou_str << " | " << mae_str << " | " << kpt_str
                << " |\n";
    }
  } else {
    std::cout
        << "| Backend | Precision | Preproc (ms) | Infer (ms) | Postproc (ms) "
           "| Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | QPS | Total Dets |\n"
        << "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | "
           ":---: | :---: | :---: |\n";

    for (const auto& r : rows) {
      if (!r.ok) {
        std::cout << "| " << r.backend_label << " | " << r.precision_label
                  << " | FAILED (" << r.error
                  << ") | - | - | - | - | - | - | - | - |\n";
        continue;
      }
      std::cout << "| " << r.backend_label << " | " << r.precision_label
                << " | " << FormatFixed(r.mean_preproc_ms, 3) << " | "
                << FormatFixed(r.mean_infer_ms, 3) << " | "
                << FormatFixed(r.mean_postproc_ms, 3) << " | "
                << FormatFixed(r.mean_total_ms, 3) << " | "
                << FormatFixed(r.p50_ms, 3) << " | "
                << FormatFixed(r.p95_ms, 3) << " | "
                << FormatFixed(r.p99_ms, 3) << " | " << FormatFixed(r.qps, 1)
                << " | " << r.total_detections << " |\n";
    }
  }
  std::cout << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  CliOptions opt;
  if (!ParseArgs(argc, argv, opt)) {
    PrintUsage(argv[0]);
    return 1;
  }
  if (opt.show_help) {
    PrintUsage(argv[0]);
    return 0;
  }

  PrintCapabilities();

  const BackendType backend_type = ParseBackendType(opt.backend_name);
  if (!opt.precision_explicit && backend_type == BackendType::kOnnxRuntime) {
    opt.precision_name = "fp32";
  }
  if (!IsBackendAvailable(backend_type)) {
    std::cerr << "Error: requested backend '" << opt.backend_name
              << "' was not enabled at build time.\n"
              << "Rebuild with -DEDGE_INFER_ENABLE_ORT=ON or "
                 "-DEDGE_INFER_ENABLE_TRT=ON, or run with --backend mock.\n";
    return 1;
  }

  if (backend_type != BackendType::kMock && opt.model_path.empty()) {
    std::cerr << "Error: --model <path> is required for backend '"
              << opt.backend_name << "'\n";
    return 1;
  }

  const std::vector<TestImage> images =
      LoadOrSynthesizeTestImages(opt.images_dir, opt.input_w, opt.input_h);

  std::string mode_desc;
  if (!opt.batch_sizes.empty()) {
    mode_desc = "batch sweep (" + JoinIntCsv(opt.batch_sizes) + ", " +
                opt.precision_name + ")";
  } else if (opt.compare_precisions) {
    mode_desc = (backend_type == BackendType::kTensorRT)
                    ? "compare FP32 vs FP16 vs INT8 (full) vs INT8+FP16"
                    : "compare FP32 vs FP16 vs INT8";
  } else {
    mode_desc = "single (" + opt.precision_name + ")";
  }

  const int effective_max_batch =
      opt.batch_sizes.empty()
          ? opt.max_batch
          : std::max(opt.max_batch, *std::max_element(opt.batch_sizes.begin(),
                                                      opt.batch_sizes.end()));

  std::cout << "Benchmark configuration:\n"
            << "  backend      : " << opt.backend_name << "\n"
            << "  model        : "
            << (opt.model_path.empty() ? "<synthetic-mock>" : opt.model_path)
            << "\n"
            << "  input        : " << opt.input_w << "x" << opt.input_h << "\n"
            << "  max_batch    : " << effective_max_batch << "\n"
            << "  cuda_postproc: " << (opt.use_cuda_postprocess ? "ON" : "OFF")
            << "\n";
  if (!opt.fp16_layers.empty()) {
    std::cout << "  fp16_layers  : " << JoinCsv(opt.fp16_layers) << "\n";
  }
  std::cout << "  test frames  : " << images.size() << "\n"
            << "  warmup       : " << opt.warmup << "\n"
            << "  iters        : " << opt.iters << "\n"
            << "  mode         : " << mode_desc << "\n";

  if (!opt.batch_sizes.empty()) {
    const PrecisionMode prec = ParsePrecisionMode(opt.precision_name);
    const std::vector<BatchBenchRow> batch_rows =
        RunBatchSweep(opt, backend_type, prec, images);
    PrintBatchMarkdownTable(batch_rows);
    for (const auto& r : batch_rows) {
      if (!r.ok) {
        return 2;
      }
    }
    return 0;
  }

  std::vector<BenchSummary> rows;

  if (opt.compare_precisions) {
    std::vector<BenchCaseSpec> cases;
    auto cache_with_suffix = [&](const std::string& suffix) -> std::string {
      if (opt.engine_cache_prefix.empty()) {
        return "";
      }
      return opt.engine_cache_prefix + "_" + suffix + ".engine";
    };

    if (backend_type == BackendType::kTensorRT) {
      const std::vector<std::string> mixed_patterns =
          opt.fp16_layers.empty()
              ? std::vector<std::string>{"/model.22", "/model.0"}
              : opt.fp16_layers;
      const std::string minmax_calib =
          opt.calib_cache_path.empty() ? "" : (opt.calib_cache_path + ".minmax");
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kFp32, "FP32", {}, cache_with_suffix("fp32"), "",
          false, 1});
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kFp16, "FP16", {}, cache_with_suffix("fp16"), "",
          false, 2});
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kInt8, "INT8 (Entropy2)", {},
          cache_with_suffix("int8"), "", false, 3});
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kInt8, "INT8+FP16 (MinMax)", mixed_patterns,
          cache_with_suffix("int8_mixed"), minmax_calib, true, 3});
    } else {
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kFp32, "FP32", {}, cache_with_suffix("fp32"), "",
          false, 1});
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kFp16, "FP16", {}, cache_with_suffix("fp16"), "",
          false, 2});
      cases.push_back(BenchCaseSpec{
          PrecisionMode::kInt8, "INT8", {}, cache_with_suffix("int8"), "",
          false, 3});
    }

    std::vector<std::vector<Detection>> fp32_ref_preds;
    bool have_ref = false;

    for (size_t idx = 0; idx < cases.size(); ++idx) {
      const BenchCaseSpec& spec = cases[idx];
      std::vector<std::vector<Detection>> cand_preds;
      BenchSummary row = RunBenchmarkCase(opt, backend_type, spec, images,
                                          /*collect_preds=*/true, cand_preds);
      if (row.ok) {
        if (idx == 0 && spec.precision == PrecisionMode::kFp32) {
          fp32_ref_preds = std::move(cand_preds);
          have_ref = true;
          row.drift = EvaluatePredictionDrift(fp32_ref_preds, fp32_ref_preds,
                                              0.5f);
          row.has_drift = true;
        } else if (have_ref) {
          row.drift =
              EvaluatePredictionDrift(fp32_ref_preds, cand_preds, 0.5f);
          row.has_drift = true;
        }
      }
      rows.push_back(std::move(row));
    }

    PrintMarkdownTable(rows, /*compare_mode=*/true);
  } else {
    const PrecisionMode prec = ParsePrecisionMode(opt.precision_name);
    BenchCaseSpec spec;
    spec.precision = prec;
    spec.fp16_fallback_patterns = opt.fp16_layers;
    spec.engine_cache_path = opt.engine_cache_path;
    spec.int8_use_minmax = opt.int8_use_minmax;
    if (backend_type == BackendType::kTensorRT &&
        prec == PrecisionMode::kInt8 && !opt.fp16_layers.empty()) {
      spec.precision_label = "INT8+FP16";
    } else {
      spec.precision_label = PrecisionLabel(prec);
    }

    std::vector<std::vector<Detection>> unused_preds;
    BenchSummary row = RunBenchmarkCase(opt, backend_type, spec, images,
                                        /*collect_preds=*/false, unused_preds);
    rows.push_back(std::move(row));
    PrintMarkdownTable(rows, /*compare_mode=*/false);
  }

  for (const auto& r : rows) {
    if (!r.ok) {
      return 2;
    }
  }
  return 0;
}
