# CMake Toolchain File for ARM64 (aarch64) Embedded Linux Cross-Compilation
# Usage:
#   cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-toolchain.cmake
#   cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-toolchain.cmake \
#         -DARM64_SYSROOT=/opt/sysroot-orin

set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

if(NOT DEFINED EDGE_INFER_CROSS_PREFIX)
  set(EDGE_INFER_CROSS_PREFIX "aarch64-linux-gnu-")
endif()

set(CMAKE_C_COMPILER   "${EDGE_INFER_CROSS_PREFIX}gcc")
set(CMAKE_CXX_COMPILER "${EDGE_INFER_CROSS_PREFIX}g++")
set(CMAKE_ASM_COMPILER "${EDGE_INFER_CROSS_PREFIX}gcc")

find_program(EDGE_INFER_ARM64_AR     NAMES "${EDGE_INFER_CROSS_PREFIX}ar")
find_program(EDGE_INFER_ARM64_RANLIB NAMES "${EDGE_INFER_CROSS_PREFIX}ranlib")
find_program(EDGE_INFER_ARM64_STRIP  NAMES "${EDGE_INFER_CROSS_PREFIX}strip")

if(EDGE_INFER_ARM64_AR)
  set(CMAKE_AR "${EDGE_INFER_ARM64_AR}" CACHE FILEPATH "ARM64 archiver")
endif()
if(EDGE_INFER_ARM64_RANLIB)
  set(CMAKE_RANLIB "${EDGE_INFER_ARM64_RANLIB}" CACHE FILEPATH "ARM64 ranlib")
endif()
if(EDGE_INFER_ARM64_STRIP)
  set(CMAKE_STRIP "${EDGE_INFER_ARM64_STRIP}" CACHE FILEPATH "ARM64 strip")
endif()

# Optional target sysroot override (CLI -DARM64_SYSROOT=... or env ARM64_SYSROOT)
if(NOT DEFINED ARM64_SYSROOT AND DEFINED ENV{ARM64_SYSROOT})
  set(ARM64_SYSROOT "$ENV{ARM64_SYSROOT}")
endif()

if(DEFINED ARM64_SYSROOT AND NOT "${ARM64_SYSROOT}" STREQUAL "")
  set(CMAKE_SYSROOT "${ARM64_SYSROOT}")
  list(APPEND CMAKE_FIND_ROOT_PATH "${ARM64_SYSROOT}")
elseif(EXISTS "/usr/aarch64-linux-gnu")
  list(APPEND CMAKE_FIND_ROOT_PATH "/usr/aarch64-linux-gnu")
endif()

# Target ARMv8-A baseline (compatible with Cortex-A55/A76, RDK X5, Jetson Orin)
set(CMAKE_C_FLAGS_INIT   "-march=armv8-a")
set(CMAKE_CXX_FLAGS_INIT "-march=armv8-a")

# Search host for build tools, target root only for headers/libraries/packages
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
