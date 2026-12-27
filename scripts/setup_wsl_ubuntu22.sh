#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EdgeInferServer - WSL2 Ubuntu 22.04 Development Environment Setup Script
# ==============================================================================
# Installs:
#   - C++17 toolchain (build-essential, cmake, ninja-build, gdb)
#   - Profiling & testing (linux-tools-generic, libgtest-dev, libopencv-dev)
#   - ARM64 cross-compilation & emulation (gcc/g++-aarch64-linux-gnu, qemu-user)
# And prints verified instructions for:
#   - CUDA 12.x Toolkit (WSL2-safe repo; never overwrites Windows GPU driver)
#   - TensorRT 10.x / 8.6+ C++ SDK
#   - ONNX Runtime C++ SDK
# ==============================================================================

echo "[1/3] Updating apt package index and installing base C++/Linux/ARM64 packages..."
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  build-essential \
  cmake \
  ninja-build \
  pkg-config \
  gdb \
  git \
  curl \
  wget \
  unzip \
  file \
  ca-certificates \
  linux-tools-generic \
  linux-tools-common \
  libgtest-dev \
  libopencv-dev \
  gcc-aarch64-linux-gnu \
  g++-aarch64-linux-gnu \
  binutils-aarch64-linux-gnu \
  qemu-user \
  python3 \
  python3-pip \
  python3-venv

echo ""
echo "[2/3] Checking installed toolchain versions..."
g++ --version | head -n 1
cmake --version | head -n 1
aarch64-linux-gnu-g++ --version | head -n 1
qemu-aarch64 --version | head -n 1

echo ""
echo "[3/3] Base packages installed successfully."
cat <<'EOF'

================================================================================
OPTIONAL ACCELERATION SDK SETUP (CUDA 12.x / TensorRT 10.x / ONNX Runtime C++)
================================================================================

1. CUDA 12.x Toolkit on WSL2 Ubuntu 22.04
   IMPORTANT: On WSL2, NEVER install the Linux NVIDIA driver meta-package
   (`cuda`). Install `cuda-toolkit-12-x` ONLY so the Windows host driver is used.

   wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   sudo apt-get install -y cuda-toolkit-12-6
   echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
   source ~/.bashrc
   nvcc --version
   nvidia-smi

2. TensorRT 10.x C++ SDK (Option A: NVIDIA APT repo, Option B: Tarball)
   --- Option A (APT, recommended on Ubuntu 22.04 + CUDA 12.x) ---
   sudo apt-get update
   sudo apt-get install -y libnvinfer-dev libnvinfer-bin libnvonnxparsers-dev
   dpkg -l | grep nvinfer

   --- Option B (Tarball from developer.nvidia.com/tensorrt) ---
   sudo mkdir -p /opt/TensorRT
   sudo tar -xzf TensorRT-10.*.Linux.x86_64-gnu.cuda-12.*.tar.gz -C /opt/TensorRT --strip-components=1
   export TRT_ROOT=/opt/TensorRT
   export LD_LIBRARY_PATH=${TRT_ROOT}/lib:${LD_LIBRARY_PATH:-}

3. ONNX Runtime C++ SDK (x86_64 Linux, GPU or CPU)
   ORT_VER=1.19.2
   # GPU package (requires CUDA 12 + cuDNN 9):
   #   ORT_PKG="onnxruntime-linux-x64-gpu-${ORT_VER}"
   # CPU package (zero CUDA dependency):
   ORT_PKG="onnxruntime-linux-x64-${ORT_VER}"
   wget "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/${ORT_PKG}.tgz"
   sudo mkdir -p /opt/onnxruntime
   sudo tar -xzf "${ORT_PKG}.tgz" -C /opt/onnxruntime --strip-components=1
   export ORT_ROOT=/opt/onnxruntime
   export LD_LIBRARY_PATH=${ORT_ROOT}/lib:${LD_LIBRARY_PATH:-}

4. Optional: NVIDIA Nsight Systems (nsys) for CUDA/TensorRT timeline profiling
   sudo apt-get install -y nsight-systems-cli

5. Build Examples
   # Pure C++17 + Mock backend + tests:
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j"$(nproc)"
   ctest --test-dir build --output-on-failure

   # With ONNX Runtime + OpenCV:
   cmake -S . -B build-ort -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DEDGE_INFER_ENABLE_ORT=ON -DORT_ROOT=/opt/onnxruntime \
     -DEDGE_INFER_ENABLE_OPENCV=ON
   cmake --build build-ort -j"$(nproc)"

   # With TensorRT + CUDA preprocess kernel + OpenCV:
   cmake -S . -B build-trt -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DEDGE_INFER_ENABLE_TRT=ON -DEDGE_INFER_ENABLE_OPENCV=ON
   cmake --build build-trt -j"$(nproc)"

   # Note on WSL2 `perf`:
   # WSL2 uses a custom Microsoft kernel; if `perf` reports kernel version
   # mismatch, invoke the installed binary directly under /usr/lib/linux-tools/
   # e.g. PERF_BIN=$(find /usr/lib/linux-tools -name perf -type f | head -n 1)
================================================================================
EOF
