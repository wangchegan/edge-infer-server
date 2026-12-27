#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <mutex>
#include <sstream>
#include <string>

namespace edge_infer {

enum class LogLevel : int {
  kDebug = 0,
  kInfo = 1,
  kWarn = 2,
  kError = 3,
};

class Logger {
 public:
  static Logger& Instance() {
    static Logger instance;
    return instance;
  }

  void SetLevel(LogLevel level) {
    level_.store(static_cast<int>(level), std::memory_order_relaxed);
  }
  LogLevel level() const {
    return static_cast<LogLevel>(level_.load(std::memory_order_relaxed));
  }

  void Log(LogLevel lvl, const char* file, int line, const std::string& msg) {
    if (static_cast<int>(lvl) < level_.load(std::memory_order_relaxed)) {
      return;
    }
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch()) %
                    1000;
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char ts[32];
    std::snprintf(ts, sizeof(ts), "%02d:%02d:%02d.%03d", tm_buf.tm_hour,
                  tm_buf.tm_min, tm_buf.tm_sec, static_cast<int>(ms.count()));

    const char* tag = "INFO";
    switch (lvl) {
      case LogLevel::kDebug:
        tag = "DEBUG";
        break;
      case LogLevel::kInfo:
        tag = "INFO";
        break;
      case LogLevel::kWarn:
        tag = "WARN";
        break;
      case LogLevel::kError:
        tag = "ERROR";
        break;
    }

    std::lock_guard<std::mutex> lock(mu_);
    std::fprintf(stderr, "[%s][%s] %s:%d: %s\n", ts, tag, file, line,
                 msg.c_str());
    std::fflush(stderr);
  }

 private:
  Logger() = default;
  std::atomic<int> level_{static_cast<int>(LogLevel::kInfo)};
  std::mutex mu_;
};

}  // namespace edge_infer

#define EI_LOG(ei_lvl, expr)                                          \
  do {                                                                \
    if (static_cast<int>(ei_lvl) >=                                   \
        static_cast<int>(::edge_infer::Logger::Instance().level())) { \
      std::ostringstream ei_oss_;                                     \
      ei_oss_ << expr;                                                \
      ::edge_infer::Logger::Instance().Log(ei_lvl, __FILE__, __LINE__,\
                                           ei_oss_.str());            \
    }                                                                 \
  } while (0)

#define EI_LOG_DEBUG(expr) EI_LOG(::edge_infer::LogLevel::kDebug, expr)
#define EI_LOG_INFO(expr) EI_LOG(::edge_infer::LogLevel::kInfo, expr)
#define EI_LOG_WARN(expr) EI_LOG(::edge_infer::LogLevel::kWarn, expr)
#define EI_LOG_ERROR(expr) EI_LOG(::edge_infer::LogLevel::kError, expr)
