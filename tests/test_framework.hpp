#pragma once

#ifdef EDGE_INFER_USE_GTEST

#include <gtest/gtest.h>

#else

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace edge_infer_test {

template <typename T, typename = void>
struct HasOstream : std::false_type {};

template <typename T>
struct HasOstream<
    T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

template <typename T>
inline std::string FormatValue(const T& val) {
  if constexpr (std::is_same_v<T, bool>) {
    return val ? "true" : "false";
  } else if constexpr (HasOstream<T>::value) {
    std::ostringstream oss;
    oss << val;
    return oss.str();
  } else if constexpr (std::is_enum_v<T>) {
    return std::to_string(
        static_cast<long long>(static_cast<std::underlying_type_t<T>>(val)));
  } else {
    return "<unprintable>";
  }
}

struct TestCase {
  const char* suite;
  const char* name;
  void (*fn)();
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> cases;
  return cases;
}

struct RunnerState {
  std::mutex log_mu;
  std::atomic<int> current_failures{0};

  static RunnerState& Instance() {
    static RunnerState state;
    return state;
  }
};

struct TestRegistrar {
  TestRegistrar(const char* suite, const char* name, void (*fn)()) {
    Registry().push_back(TestCase{suite, name, fn});
  }
};

inline void RecordFailure(const char* file, int line, const std::string& detail) {
  auto& st = RunnerState::Instance();
  st.current_failures.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(st.log_mu);
  std::cerr << file << ":" << line << ": Failure: " << detail << "\n";
}

inline bool CheckBool(bool cond, bool expected, const char* expr, const char* file,
                      int line) {
  if (cond == expected) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << expr << ") to be " << (expected ? "true" : "false")
      << ", actual: " << (cond ? "true" : "false");
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckEq(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs == rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected equality of (" << lstr << ") == (" << rstr << ")\n"
      << "  Actual: " << FormatValue(lhs) << " vs " << FormatValue(rhs);
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckNe(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs != rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << lstr << ") != (" << rstr << "), both equal to "
      << FormatValue(lhs);
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckLt(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs < rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << lstr << ") < (" << rstr << "), actual: " << FormatValue(lhs)
      << " vs " << FormatValue(rhs);
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckLe(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs <= rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << lstr << ") <= (" << rstr << "), actual: " << FormatValue(lhs)
      << " vs " << FormatValue(rhs);
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckGt(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs > rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << lstr << ") > (" << rstr << "), actual: " << FormatValue(lhs)
      << " vs " << FormatValue(rhs);
  RecordFailure(file, line, oss.str());
  return false;
}

template <typename L, typename R>
inline bool CheckGe(const L& lhs, const R& rhs, const char* lstr, const char* rstr,
                    const char* file, int line) {
  if (lhs >= rhs) {
    return true;
  }
  std::ostringstream oss;
  oss << "Expected (" << lstr << ") >= (" << rstr << "), actual: " << FormatValue(lhs)
      << " vs " << FormatValue(rhs);
  RecordFailure(file, line, oss.str());
  return false;
}

inline bool CheckNear(double lhs, double rhs, double abs_err, const char* lstr,
                      const char* rstr, const char* file, int line) {
  const double diff = std::fabs(lhs - rhs);
  if (!std::isnan(diff) && diff <= abs_err) {
    return true;
  }
  std::ostringstream oss;
  oss << "Difference between (" << lstr << ") and (" << rstr << ") is " << diff
      << ", which exceeds " << abs_err << " (lhs=" << lhs << ", rhs=" << rhs << ")";
  RecordFailure(file, line, oss.str());
  return false;
}

}  // namespace edge_infer_test

#define TEST(suite, name)                                                           \
  static void EdgeInferTestFn_##suite##_##name();                                   \
  [[maybe_unused]] static const ::edge_infer_test::TestRegistrar                    \
      kEdgeInferTestReg_##suite##_##name(#suite, #name,                             \
                                         &EdgeInferTestFn_##suite##_##name);        \
  static void EdgeInferTestFn_##suite##_##name()

#define EXPECT_TRUE(cond)                                                           \
  do {                                                                              \
    ::edge_infer_test::CheckBool(static_cast<bool>(cond), true, #cond, __FILE__,    \
                                 __LINE__);                                         \
  } while (0)

#define EXPECT_FALSE(cond)                                                          \
  do {                                                                              \
    ::edge_infer_test::CheckBool(static_cast<bool>(cond), false, #cond, __FILE__,   \
                                 __LINE__);                                         \
  } while (0)

#define EXPECT_EQ(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckEq((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_NE(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckNe((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_LT(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckLt((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_LE(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckLe((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_GT(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckGt((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_GE(a, b)                                                             \
  do {                                                                              \
    ::edge_infer_test::CheckGe((a), (b), #a, #b, __FILE__, __LINE__);               \
  } while (0)

#define EXPECT_NEAR(a, b, abs_err)                                                  \
  do {                                                                              \
    ::edge_infer_test::CheckNear(static_cast<double>(a), static_cast<double>(b),    \
                                 static_cast<double>(abs_err), #a, #b, __FILE__,    \
                                 __LINE__);                                         \
  } while (0)

#define ASSERT_TRUE(cond)                                                           \
  do {                                                                              \
    if (!::edge_infer_test::CheckBool(static_cast<bool>(cond), true, #cond,         \
                                      __FILE__, __LINE__)) {                        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_FALSE(cond)                                                          \
  do {                                                                              \
    if (!::edge_infer_test::CheckBool(static_cast<bool>(cond), false, #cond,        \
                                      __FILE__, __LINE__)) {                        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_EQ(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckEq((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_NE(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckNe((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_LT(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckLt((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_LE(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckLe((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_GT(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckGt((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_GE(a, b)                                                             \
  do {                                                                              \
    if (!::edge_infer_test::CheckGe((a), (b), #a, #b, __FILE__, __LINE__)) {        \
      return;                                                                       \
    }                                                                               \
  } while (0)

#define ASSERT_NEAR(a, b, abs_err)                                                  \
  do {                                                                              \
    if (!::edge_infer_test::CheckNear(static_cast<double>(a),                       \
                                      static_cast<double>(b),                       \
                                      static_cast<double>(abs_err), #a, #b,         \
                                      __FILE__, __LINE__)) {                        \
      return;                                                                       \
    }                                                                               \
  } while (0)

int main() {
  const auto& tests = ::edge_infer_test::Registry();
  auto& state = ::edge_infer_test::RunnerState::Instance();

  std::cout << "[==========] Running " << tests.size() << " test(s).\n";
  size_t passed = 0;
  std::vector<std::string> failed_names;

  for (const auto& tc : tests) {
    const std::string full_name = std::string(tc.suite) + "." + tc.name;
    std::cout << "[ RUN      ] " << full_name << "\n" << std::flush;
    state.current_failures.store(0, std::memory_order_relaxed);

    const auto t0 = std::chrono::steady_clock::now();
    try {
      tc.fn();
    } catch (const std::exception& ex) {
      ::edge_infer_test::RecordFailure(
          __FILE__, __LINE__,
          std::string("Unhandled std::exception: ") + ex.what());
    } catch (...) {
      ::edge_infer_test::RecordFailure(__FILE__, __LINE__,
                                       "Unhandled unknown exception");
    }
    const auto t1 = std::chrono::steady_clock::now();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    if (state.current_failures.load(std::memory_order_relaxed) == 0) {
      ++passed;
      std::cout << "[       OK ] " << full_name << " (" << ms << " ms)\n";
    } else {
      failed_names.push_back(full_name);
      std::cout << "[  FAILED  ] " << full_name << " (" << ms << " ms)\n";
    }
  }

  std::cout << "[==========] " << tests.size() << " test(s) ran.\n";
  std::cout << "[  PASSED  ] " << passed << " test(s).\n";
  if (!failed_names.empty()) {
    std::cout << "[  FAILED  ] " << failed_names.size()
              << " test(s), listed below:\n";
    for (const auto& name : failed_names) {
      std::cout << "[  FAILED  ] " << name << "\n";
    }
    return 1;
  }
  return 0;
}

#endif  // EDGE_INFER_USE_GTEST
