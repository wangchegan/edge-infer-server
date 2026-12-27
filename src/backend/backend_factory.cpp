#include "edge_infer/infer_backend.hpp"

#include <algorithm>
#include <cctype>
#include <memory>
#include <sstream>
#include <string>

#include "edge_infer/logger.hpp"

namespace edge_infer {

std::unique_ptr<IInferBackend> CreateMockBackend();

#ifdef EDGE_INFER_ENABLE_ORT
std::unique_ptr<IInferBackend> CreateOrtBackend();
#endif

#ifdef EDGE_INFER_ENABLE_TRT
std::unique_ptr<IInferBackend> CreateTrtBackend();
#endif

namespace {

void LogMessage(LogLevel lvl, int line, const std::string& msg) {
  Logger::Instance().Log(lvl, __FILE__, line, msg);
}

std::string ToLowerAscii(const std::string& input) {
  std::string out;
  out.reserve(input.size());
  for (char ch : input) {
    out.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
  }
  return out;
}

}  // namespace

std::unique_ptr<IInferBackend> CreateBackend(BackendType type) {
  switch (type) {
    case BackendType::kMock:
      return CreateMockBackend();
    case BackendType::kOnnxRuntime:
#ifdef EDGE_INFER_ENABLE_ORT
      return CreateOrtBackend();
#else
      LogMessage(
          LogLevel::kError, __LINE__,
          "ONNX Runtime backend requested, but EDGE_INFER_ENABLE_ORT is OFF");
      return nullptr;
#endif
    case BackendType::kTensorRT:
#ifdef EDGE_INFER_ENABLE_TRT
      return CreateTrtBackend();
#else
      LogMessage(
          LogLevel::kError, __LINE__,
          "TensorRT backend requested, but EDGE_INFER_ENABLE_TRT is OFF");
      return nullptr;
#endif
  }
  std::ostringstream oss;
  oss << "Unknown BackendType value: " << static_cast<int>(type);
  LogMessage(LogLevel::kError, __LINE__, oss.str());
  return nullptr;
}

BackendType ParseBackendType(const std::string& name) {
  const std::string lower = ToLowerAscii(name);
  if (lower == "mock") {
    return BackendType::kMock;
  }
  if (lower == "ort" || lower == "onnx" || lower == "onnxruntime") {
    return BackendType::kOnnxRuntime;
  }
  if (lower == "trt" || lower == "tensorrt") {
    return BackendType::kTensorRT;
  }
  std::ostringstream oss;
  oss << "Unknown backend name '" << name
      << "', falling back to mock backend";
  LogMessage(LogLevel::kWarn, __LINE__, oss.str());
  return BackendType::kMock;
}

PrecisionMode ParsePrecisionMode(const std::string& name) {
  const std::string lower = ToLowerAscii(name);
  if (lower == "fp32" || lower == "float32") {
    return PrecisionMode::kFp32;
  }
  if (lower == "fp16" || lower == "float16" || lower == "half") {
    return PrecisionMode::kFp16;
  }
  if (lower == "int8") {
    return PrecisionMode::kInt8;
  }
  std::ostringstream oss;
  oss << "Unknown precision mode '" << name << "', falling back to fp32";
  LogMessage(LogLevel::kWarn, __LINE__, oss.str());
  return PrecisionMode::kFp32;
}

}  // namespace edge_infer
