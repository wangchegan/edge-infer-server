cmake_minimum_required(VERSION 3.18)
project(edge_infer_server VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(EDGE_INFER_ENABLE_ORT "Enable ONNX Runtime C++ backend" OFF)
option(EDGE_INFER_ENABLE_TRT "Enable TensorRT C++ backend (requires CUDA)" OFF)
option(EDGE_INFER_ENABLE_CUDA "Enable CUDA preprocessing kernel" OFF)
option(EDGE_INFER_ENABLE_LLAMA "Enable llama.cpp edge LLM benchmark module" OFF)
option(EDGE_INFER_ENABLE_OPENCV "Enable OpenCV image I/O acceleration" OFF)
option(EDGE_INFER_ENABLE_ASAN "Enable AddressSanitizer + UBSan" OFF)
option(EDGE_INFER_ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(EDGE_INFER_BUILD_TESTS "Build unit and integration tests" ON)

if(EDGE_INFER_ENABLE_TRT)
  set(EDGE_INFER_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()

if(EDGE_INFER_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;87;89")
  endif()
endif()

# Compiler warnings & sanitizer flags (scoped to CXX so nvcc never receives -Wall)
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4> $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
else()
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
  )
  if(EDGE_INFER_ENABLE_ASAN AND EDGE_INFER_ENABLE_TSAN)
    message(FATAL_ERROR "Cannot enable both ASan and TSan simultaneously")
  endif()
  if(EDGE_INFER_ENABLE_ASAN)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined>
      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
      $<$<COMPILE_LANGUAGE:CXX>:-g>
    )
    add_link_options(-fsanitize=address,undefined)
  endif()
  if(EDGE_INFER_ENABLE_TSAN)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=thread>
      $<$<COMPILE_LANGUAGE:CXX>:-fno-omit-frame-pointer>
      $<$<COMPILE_LANGUAGE:CXX>:-g>
    )
    add_link_options(-fsanitize=thread)
  endif()
endif()

find_package(Threads REQUIRED)

# Optional dependencies
if(EDGE_INFER_ENABLE_OPENCV)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
endif()

if(EDGE_INFER_ENABLE_ORT)
  set(ORT_ROOT "" CACHE PATH "Root directory of ONNX Runtime C++ SDK")
  set(_ORT_FIND_EXTRA "")
  if(ORT_ROOT)
    set(_ORT_FIND_EXTRA NO_CMAKE_FIND_ROOT_PATH)
  endif()
  find_path(ORT_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS "${ORT_ROOT}/include" "${ORT_ROOT}/include/onnxruntime/core/session"
          /usr/include/onnxruntime /usr/local/include/onnxruntime /opt/onnxruntime/include
    ${_ORT_FIND_EXTRA}
  )
  find_library(ORT_LIBRARY
    NAMES onnxruntime
    HINTS "${ORT_ROOT}/lib" /usr/lib /usr/local/lib /opt/onnxruntime/lib
    ${_ORT_FIND_EXTRA}
  )
  if(NOT ORT_INCLUDE_DIR OR NOT ORT_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found. Set -DORT_ROOT=/path/to/onnxruntime")
  endif()
endif()

if(EDGE_INFER_ENABLE_TRT)
  set(TRT_ROOT "" CACHE PATH "Root directory of TensorRT SDK")
  set(_TRT_FIND_EXTRA "")
  if(TRT_ROOT)
    set(_TRT_FIND_EXTRA NO_CMAKE_FIND_ROOT_PATH)
  endif()
  find_path(TRT_INCLUDE_DIR
    NAMES NvInfer.h
    HINTS "${TRT_ROOT}/include" /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu /usr/local/tensorrt/include
    ${_TRT_FIND_EXTRA}
  )
  find_library(TRT_NVINFER_LIB
    NAMES nvinfer
    HINTS "${TRT_ROOT}/lib" /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/local/tensorrt/lib
    ${_TRT_FIND_EXTRA}
  )
  find_library(TRT_NVONNXPARSER_LIB
    NAMES nvonnxparser
    HINTS "${TRT_ROOT}/lib" /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/local/tensorrt/lib
    ${_TRT_FIND_EXTRA}
  )
  if(NOT TRT_INCLUDE_DIR OR NOT TRT_NVINFER_LIB OR NOT TRT_NVONNXPARSER_LIB)
    message(FATAL_ERROR "TensorRT not found. Set -DTRT_ROOT=/path/to/TensorRT")
  endif()
  find_package(CUDAToolkit REQUIRED)
elseif(EDGE_INFER_ENABLE_CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

if(EDGE_INFER_ENABLE_LLAMA)
  set(LLAMA_ROOT "" CACHE PATH "Root directory of installed llama.cpp SDK")
  set(_LLAMA_FIND_EXTRA "")
  if(LLAMA_ROOT)
    set(_LLAMA_FIND_EXTRA NO_CMAKE_FIND_ROOT_PATH)
  endif()
  find_path(LLAMA_INCLUDE_DIR
    NAMES llama.h
    HINTS "${LLAMA_ROOT}/include" /opt/llama.cpp/include /usr/local/include
    ${_LLAMA_FIND_EXTRA}
  )
  find_library(LLAMA_LIBRARY
    NAMES llama
    HINTS "${LLAMA_ROOT}/lib" "${LLAMA_ROOT}/lib64" /opt/llama.cpp/lib /usr/local/lib
    ${_LLAMA_FIND_EXTRA}
  )
  find_library(GGML_LIBRARY
    NAMES ggml
    HINTS "${LLAMA_ROOT}/lib" "${LLAMA_ROOT}/lib64" /opt/llama.cpp/lib /usr/local/lib
    ${_LLAMA_FIND_EXTRA}
  )
  if(NOT LLAMA_INCLUDE_DIR OR NOT LLAMA_LIBRARY)
    message(FATAL_ERROR "llama.cpp not found. Set -DLLAMA_ROOT=/path/to/llama_install")
  endif()
  if(NOT EDGE_INFER_ENABLE_CUDA)
    find_package(CUDAToolkit QUIET)
  endif()
endif()

# Core library sources
set(EDGE_INFER_CORE_SOURCES
  src/protocol/protocol.cpp
  src/preprocess/preprocess_cpu.cpp
  src/postprocess/yolo_postprocess.cpp
  src/backend/mock_backend.cpp
  src/backend/backend_factory.cpp
  src/engine/scheduler.cpp
  src/network/shm_pool_linux.cpp
  src/llm/llm_metrics.cpp
)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND EDGE_INFER_CORE_SOURCES src/network/epoll_server_linux.cpp)
elseif(WIN32)
  list(APPEND EDGE_INFER_CORE_SOURCES src/network/win_server.cpp)
else()
  message(FATAL_ERROR "Unsupported platform '${CMAKE_SYSTEM_NAME}': epoll backend requires Linux, Winsock2 backend requires Windows")
endif()

if(EDGE_INFER_ENABLE_CUDA)
  list(APPEND EDGE_INFER_CORE_SOURCES
    src/preprocess/preprocess_cuda.cu
    src/postprocess/yolo_postprocess_cuda.cu
  )
endif()

if(EDGE_INFER_ENABLE_ORT)
  list(APPEND EDGE_INFER_CORE_SOURCES src/backend/ort_backend.cpp)
endif()

if(EDGE_INFER_ENABLE_TRT)
  list(APPEND EDGE_INFER_CORE_SOURCES
    src/backend/trt_calibrator.cpp
    src/backend/trt_backend.cpp
  )
endif()

add_library(edge_infer_core STATIC ${EDGE_INFER_CORE_SOURCES})
target_include_directories(edge_infer_core
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(edge_infer_core PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_libraries(edge_infer_core PUBLIC rt)
endif()

if(WIN32)
  target_link_libraries(edge_infer_core PUBLIC ws2_32)
endif()

if(EDGE_INFER_ENABLE_OPENCV)
  target_compile_definitions(edge_infer_core PUBLIC EDGE_INFER_ENABLE_OPENCV)
  target_link_libraries(edge_infer_core PUBLIC ${OpenCV_LIBS})
  target_include_directories(edge_infer_core PUBLIC ${OpenCV_INCLUDE_DIRS})
endif()

if(EDGE_INFER_ENABLE_CUDA)
  target_compile_definitions(edge_infer_core PUBLIC EDGE_INFER_ENABLE_CUDA)
  target_link_libraries(edge_infer_core PUBLIC CUDA::cudart)
endif()

if(EDGE_INFER_ENABLE_ORT)
  target_compile_definitions(edge_infer_core PUBLIC EDGE_INFER_ENABLE_ORT)
  target_include_directories(edge_infer_core PUBLIC ${ORT_INCLUDE_DIR})
  target_link_libraries(edge_infer_core PUBLIC ${ORT_LIBRARY})
endif()

if(EDGE_INFER_ENABLE_TRT)
  target_compile_definitions(edge_infer_core PUBLIC EDGE_INFER_ENABLE_TRT)
  target_include_directories(edge_infer_core PUBLIC ${TRT_INCLUDE_DIR})
  target_link_libraries(edge_infer_core PUBLIC ${TRT_NVINFER_LIB} ${TRT_NVONNXPARSER_LIB})
endif()

# Applications
add_executable(edge_infer_server src/apps/edge_infer_server_main.cpp)
target_link_libraries(edge_infer_server PRIVATE edge_infer_core)

add_executable(edge_infer_bench_client src/apps/bench_client_main.cpp)
target_link_libraries(edge_infer_bench_client PRIVATE edge_infer_core)

add_executable(edge_infer_quant_bench src/apps/trt_quant_bench_main.cpp)
target_link_libraries(edge_infer_quant_bench PRIVATE edge_infer_core)

add_executable(edge_infer_llm_bench src/apps/llm_quant_bench_main.cpp)
target_link_libraries(edge_infer_llm_bench PRIVATE edge_infer_core)
if(EDGE_INFER_ENABLE_LLAMA)
  target_compile_definitions(edge_infer_llm_bench PRIVATE EDGE_INFER_ENABLE_LLAMA)
  target_include_directories(edge_infer_llm_bench PRIVATE ${LLAMA_INCLUDE_DIR})
  target_link_libraries(edge_infer_llm_bench PRIVATE ${LLAMA_LIBRARY})
  if(GGML_LIBRARY)
    target_link_libraries(edge_infer_llm_bench PRIVATE ${GGML_LIBRARY})
  endif()
  if(CUDAToolkit_FOUND AND NOT EDGE_INFER_ENABLE_CUDA)
    target_compile_definitions(edge_infer_llm_bench PRIVATE EDGE_INFER_ENABLE_CUDA)
    target_link_libraries(edge_infer_llm_bench PRIVATE CUDA::cudart)
  endif()
  if(UNIX AND NOT APPLE AND LLAMA_ROOT)
    set_target_properties(edge_infer_llm_bench PROPERTIES
      BUILD_RPATH "${LLAMA_ROOT}/lib;${LLAMA_ROOT}/lib64"
    )
  endif()
endif()

# Tests
if(EDGE_INFER_BUILD_TESTS)
  enable_testing()
  find_package(GTest QUIET)
  if(GTest_FOUND)
    message(STATUS "GoogleTest found: building tests with GTest::gtest_main")
  else()
    message(STATUS "GoogleTest not found: building tests with built-in lightweight test harness")
  endif()

  function(edge_infer_add_test target_name src_file)
    add_executable(${target_name} ${src_file})
    target_link_libraries(${target_name} PRIVATE edge_infer_core)
    target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    if(GTest_FOUND)
      target_compile_definitions(${target_name} PRIVATE EDGE_INFER_USE_GTEST)
      target_link_libraries(${target_name} PRIVATE GTest::gtest_main)
    endif()
    add_test(NAME ${target_name} COMMAND ${target_name})
  endfunction()

  edge_infer_add_test(test_protocol tests/test_protocol.cpp)
  edge_infer_add_test(test_concurrency tests/test_concurrency.cpp)
  edge_infer_add_test(test_yolo_postprocess tests/test_yolo_postprocess.cpp)
  edge_infer_add_test(test_scheduler_and_e2e tests/test_scheduler_and_e2e.cpp)
  edge_infer_add_test(test_llm_metrics tests/test_llm_metrics.cpp)
endif()
