#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EdgeInferServer - ARM64 (aarch64) Cross-Compilation & Verification Script
# ==============================================================================
# Usage:
#   bash scripts/run_cross_build.sh [build_dir] [extra cmake args...]
# Environment overrides:
#   ARM64_SYSROOT=/path/to/sysroot
#   JOBS=8
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${PROJECT_ROOT}/build-arm64}"
if [[ $# -gt 0 ]]; then
  shift
fi
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

if ! command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
  echo "[ERROR] aarch64-linux-gnu-g++ not found in PATH." >&2
  echo "Install on Ubuntu/WSL2 with:" >&2
  echo "  sudo apt-get update && sudo apt-get install -y gcc-aarch64-linux-gnu g++-aarch64-linux-gnu qemu-user" >&2
  exit 1
fi

CMAKE_GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  CMAKE_GENERATOR_ARGS=(-G Ninja)
fi

SYSROOT_ARGS=()
if [[ -n "${ARM64_SYSROOT:-}" ]]; then
  SYSROOT_ARGS+=(-DARM64_SYSROOT="${ARM64_SYSROOT}")
fi

echo "[1/3] Configuring ARM64 cross-build in ${BUILD_DIR}..."
cmake -S "${PROJECT_ROOT}" -B "${BUILD_DIR}" \
  "${CMAKE_GENERATOR_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="${PROJECT_ROOT}/cmake/aarch64-toolchain.cmake" \
  -DEDGE_INFER_BUILD_TESTS=ON \
  "${SYSROOT_ARGS[@]}" \
  "$@"

echo "[2/3] Building ARM64 targets (jobs=${JOBS})..."
cmake --build "${BUILD_DIR}" -j"${JOBS}"

SERVER_BIN="${BUILD_DIR}/edge_infer_server"
if [[ ! -f "${SERVER_BIN}" ]]; then
  echo "[ERROR] Expected binary not found: ${SERVER_BIN}" >&2
  exit 1
fi

echo "[3/3] Verifying ELF architecture..."
if command -v file >/dev/null 2>&1; then
  FILE_OUT="$(file "${SERVER_BIN}")"
  echo "  file: ${FILE_OUT}"
  if ! echo "${FILE_OUT}" | grep -Eq "ELF 64-bit LSB.*(ARM aarch64|aarch64)"; then
    echo "[ERROR] Binary is not an ARM64 (aarch64) ELF executable!" >&2
    exit 1
  fi
fi

READELF_BIN=""
if command -v aarch64-linux-gnu-readelf >/dev/null 2>&1; then
  READELF_BIN="aarch64-linux-gnu-readelf"
elif command -v readelf >/dev/null 2>&1; then
  READELF_BIN="readelf"
fi

if [[ -n "${READELF_BIN}" ]]; then
  "${READELF_BIN}" -h "${SERVER_BIN}" | grep -E "Class:|Data:|Machine:|OS/ABI:"
fi

# Run ARM64 unit tests under QEMU user-mode emulation if available
QEMU_BIN=""
if command -v qemu-aarch64 >/dev/null 2>&1; then
  QEMU_BIN="qemu-aarch64"
elif command -v qemu-aarch64-static >/dev/null 2>&1; then
  QEMU_BIN="qemu-aarch64-static"
fi

if [[ -n "${QEMU_BIN}" ]]; then
  QEMU_SYSROOT="${ARM64_SYSROOT:-/usr/aarch64-linux-gnu}"
  echo ""
  echo "[QEMU] Running ARM64 test suite via ${QEMU_BIN} -L ${QEMU_SYSROOT}..."
  for test_bin in test_protocol test_concurrency test_yolo_postprocess test_scheduler_and_e2e test_llm_metrics; do
    if [[ -x "${BUILD_DIR}/${test_bin}" ]]; then
      echo "--- ${test_bin} ---"
      "${QEMU_BIN}" -L "${QEMU_SYSROOT}" "${BUILD_DIR}/${test_bin}"
    fi
  done
  echo "[OK] All ARM64 unit tests passed under QEMU!"
else
  echo ""
  echo "[INFO] qemu-aarch64 not installed; skipping ARM64 test execution."
  echo "       Install with: sudo apt-get install -y qemu-user"
fi
