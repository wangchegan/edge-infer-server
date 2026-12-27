#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EdgeInferServer - End-to-End Benchmark & Profiling Harness (TCP + UDS + SHM)
# ==============================================================================
# Starts `edge_infer_server`, runs `edge_infer_bench_client` over TCP loopback,
# Linux AF_UNIX Unix Domain Socket (copy), and UDS + POSIX SHM zero-copy,
# optionally captures Linux `perf` or NVIDIA `nsys` profiles, and gracefully
# stops the server via SIGINT.
#
# Usage:
#   bash scripts/run_bench.sh [options]
#
# Options:
#   --build-dir <dir>       CMake build directory (default: build-release or build)
#   --backend <mock|ort|trt> Inference backend (default: mock)
#   --model <path>          Model path (.onnx or .engine)
#   --engine-cache <path>   TensorRT serialized .engine cache path
#   --calib-dir <dir>       INT8 PTQ calibration image directory
#   --calib-cache <path>    INT8 calibration table cache path
#   --precision <fp32|fp16|int8> Precision mode (default: fp16)
#   --fp16-layers <csv>     Comma-separated TRT layer patterns forced to FP16 in INT8 mode
#   --cpu-postproc          Disable fused CUDA YOLOv8 postprocess (use CPU decode)
#   --ready-timeout <sec>   Server readiness timeout in seconds (default: 180 for trt, 15 otherwise)
#   --workers <N>           Server worker threads (default: 4)
#   --queue-cap <N>         Server bounded queue capacity (default: 64)
#   --max-batch <N>         Dynamic batch max size (default: 1)
#   --batch-wait-us <us>    Dynamic batch coalescing window in us (default: 0)
#   --shm-slots <N>         POSIX SHM arena slot count (default: 32)
#   --mock-us <us>          Mock inference latency in us (default: 500)
#   --threads <N>           Benchmark client concurrency (default: 8)
#   --duration <sec>        Benchmark duration per transport in seconds (default: 5)
#   --width <W>             Synthetic input frame width (default: 640)
#   --height <H>            Synthetic input frame height (default: 640)
#   --port <port>           TCP port for benchmark server (default: 19090)
#   --uds <path>            Unix Domain Socket path (default: /tmp/edge_infer_bench_<pid>.sock)
#   --out-dir <dir>         Directory for JSON reports & profiles (default: bench_results)
#   --perf                  Attach Linux `perf record` to the server process
#   --nsys                  Launch server under NVIDIA Nsight Systems (`nsys profile`)
#   -h, --help              Show this help
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR=""
BACKEND="mock"
MODEL_PATH=""
ENGINE_CACHE=""
CALIB_DIR=""
CALIB_CACHE=""
PRECISION="fp16"
FP16_LAYERS=""
CPU_POSTPROC=0
READY_TIMEOUT=""
WORKERS=4
QUEUE_CAP=64
MAX_BATCH=1
BATCH_WAIT_US=0
SHM_SLOTS=32
MOCK_US=500
THREADS=8
DURATION=5
WIDTH=640
HEIGHT=640
PORT=19090
UDS_PATH="/tmp/edge_infer_bench_$$.sock"
SHM_NAME="/edge_infer_bench_$$"
OUT_DIR="${PROJECT_ROOT}/bench_results"
ENABLE_PERF=0
ENABLE_NSYS=0

usage() {
  awk '/^# Usage:/{f=1} f && /^# ====/{exit} f{sub(/^# ?/, ""); print}' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)     BUILD_DIR="$2"; shift 2 ;;
    --backend)       BACKEND="$2"; shift 2 ;;
    --model)         MODEL_PATH="$2"; shift 2 ;;
    --engine-cache)  ENGINE_CACHE="$2"; shift 2 ;;
    --calib-dir)     CALIB_DIR="$2"; shift 2 ;;
    --calib-cache)   CALIB_CACHE="$2"; shift 2 ;;
    --precision)     PRECISION="$2"; shift 2 ;;
    --fp16-layers)   FP16_LAYERS="$2"; shift 2 ;;
    --cpu-postproc)  CPU_POSTPROC=1; shift ;;
    --ready-timeout) READY_TIMEOUT="$2"; shift 2 ;;
    --workers)       WORKERS="$2"; shift 2 ;;
    --queue-cap)     QUEUE_CAP="$2"; shift 2 ;;
    --max-batch)     MAX_BATCH="$2"; shift 2 ;;
    --batch-wait-us) BATCH_WAIT_US="$2"; shift 2 ;;
    --shm-slots)     SHM_SLOTS="$2"; shift 2 ;;
    --mock-us)       MOCK_US="$2"; shift 2 ;;
    --threads)       THREADS="$2"; shift 2 ;;
    --duration)      DURATION="$2"; shift 2 ;;
    --width)         WIDTH="$2"; shift 2 ;;
    --height)        HEIGHT="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --uds)           UDS_PATH="$2"; shift 2 ;;
    --out-dir)       OUT_DIR="$2"; shift 2 ;;
    --perf)          ENABLE_PERF=1; shift ;;
    --nsys)          ENABLE_NSYS=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ "${ENABLE_PERF}" -eq 1 && "${ENABLE_NSYS}" -eq 1 ]]; then
  echo "[ERROR] Cannot combine --perf and --nsys simultaneously (nsys wraps server PID)." >&2
  exit 1
fi

if [[ -z "${READY_TIMEOUT}" ]]; then
  if [[ "${BACKEND}" == "trt" ]]; then
    READY_TIMEOUT=180
  else
    READY_TIMEOUT=15
  fi
fi

if [[ -z "${BUILD_DIR}" ]]; then
  if [[ -x "${PROJECT_ROOT}/build-release/edge_infer_server" ]]; then
    BUILD_DIR="${PROJECT_ROOT}/build-release"
  elif [[ -x "${PROJECT_ROOT}/build/edge_infer_server" ]]; then
    BUILD_DIR="${PROJECT_ROOT}/build"
  else
    echo "[ERROR] Cannot locate edge_infer_server binary. Build first or pass --build-dir." >&2
    exit 1
  fi
fi

SERVER_BIN="${BUILD_DIR}/edge_infer_server"
CLIENT_BIN="${BUILD_DIR}/edge_infer_bench_client"

if [[ ! -x "${SERVER_BIN}" || ! -x "${CLIENT_BIN}" ]]; then
  echo "[ERROR] Missing binaries in ${BUILD_DIR} (need edge_infer_server and edge_infer_bench_client)." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
rm -f "${UDS_PATH}"

SERVER_PID=""
PERF_PID=""
SERVER_LOG="${OUT_DIR}/server.log"

cleanup() {
  local exit_code=$?
  if [[ -n "${PERF_PID}" ]] && kill -0 "${PERF_PID}" 2>/dev/null; then
    kill -INT "${PERF_PID}" 2>/dev/null || true
    wait "${PERF_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo ""
    echo "[STOP] Sending SIGINT to edge_infer_server (pid=${SERVER_PID}) for graceful drain..."
    kill -INT "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 50); do
      if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "[WARN] Server still running after 5s; sending SIGTERM..."
      kill -TERM "${SERVER_PID}" 2>/dev/null || true
      wait "${SERVER_PID}" 2>/dev/null || true
    else
      wait "${SERVER_PID}" 2>/dev/null || true
    fi
  fi
  rm -f "${UDS_PATH}"
  if [[ "$(uname -s)" == "Linux" ]]; then
    rm -f "/dev/shm${SHM_NAME}" 2>/dev/null || true
  fi
  exit "${exit_code}"
}
trap cleanup EXIT

FRAME_BYTES=$((WIDTH * HEIGHT * 3))
SHM_SLOT_BYTES=$((FRAME_BYTES > 2097152 ? FRAME_BYTES : 2097152))

SERVER_CMD=(
  "${SERVER_BIN}"
  --backend "${BACKEND}"
  --precision "${PRECISION}"
  --workers "${WORKERS}"
  --queue-cap "${QUEUE_CAP}"
  --max-batch "${MAX_BATCH}"
  --batch-wait-us "${BATCH_WAIT_US}"
  --mock-us "${MOCK_US}"
  --input-w "${WIDTH}"
  --input-h "${HEIGHT}"
  --tcp-host 127.0.0.1
  --tcp-port "${PORT}"
  --uds "${UDS_PATH}"
)

if [[ "$(uname -s)" == "Linux" ]]; then
  SERVER_CMD+=(
    --shm-name "${SHM_NAME}"
    --shm-slots "${SHM_SLOTS}"
    --shm-slot-bytes "${SHM_SLOT_BYTES}"
  )
fi

if [[ -n "${MODEL_PATH}" ]]; then
  SERVER_CMD+=(--model "${MODEL_PATH}")
fi
if [[ -n "${ENGINE_CACHE}" ]]; then
  SERVER_CMD+=(--engine-cache "${ENGINE_CACHE}")
fi
if [[ -n "${CALIB_DIR}" ]]; then
  SERVER_CMD+=(--calib-dir "${CALIB_DIR}")
fi
if [[ -n "${CALIB_CACHE}" ]]; then
  SERVER_CMD+=(--calib-cache "${CALIB_CACHE}")
fi
if [[ -n "${FP16_LAYERS}" ]]; then
  SERVER_CMD+=(--fp16-layers "${FP16_LAYERS}")
fi
if [[ "${CPU_POSTPROC}" -eq 1 ]]; then
  SERVER_CMD+=(--cpu-postproc)
fi

echo "======================================================================"
echo " EdgeInferServer Benchmark Runner"
echo "   Backend   : ${BACKEND} (precision=${PRECISION}, workers=${WORKERS}, queue_cap=${QUEUE_CAP}, max_batch=${MAX_BATCH}, batch_wait_us=${BATCH_WAIT_US})"
echo "   Workload  : ${WIDTH}x${HEIGHT} BGR888, threads=${THREADS}, duration=${DURATION}s"
echo "   Endpoints : TCP 127.0.0.1:${PORT} | UDS ${UDS_PATH} | SHM ${SHM_NAME} (${SHM_SLOTS} slots)"
echo "   Output    : ${OUT_DIR}"
echo "======================================================================"

if [[ "${ENABLE_NSYS}" -eq 1 ]]; then
  if ! command -v nsys >/dev/null 2>&1; then
    echo "[ERROR] --nsys requested, but 'nsys' not found in PATH." >&2
    exit 1
  fi
  echo "[START] Launching edge_infer_server under Nsight Systems (nsys)..."
  nsys profile \
    --trace=cuda,nvtx \
    --sample=none \
    --cpuctxsw=none \
    -o "${OUT_DIR}/edge_infer_nsys" \
    --force-overwrite=true \
    "${SERVER_CMD[@]}" >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
else
  echo "[START] Launching edge_infer_server..."
  "${SERVER_CMD[@]}" >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!
fi

# Wait for server readiness via a lightweight Ping probe
READY=0
MAX_POLLS=$((READY_TIMEOUT * 10))
for _ in $(seq 1 "${MAX_POLLS}"); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[ERROR] edge_infer_server exited prematurely! Server log:" >&2
    cat "${SERVER_LOG}" >&2
    exit 1
  fi
  if "${CLIENT_BIN}" --host 127.0.0.1 --port "${PORT}" --threads 1 --requests 1 --ping-only >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "[ERROR] Timed out waiting for edge_infer_server on 127.0.0.1:${PORT}." >&2
  cat "${SERVER_LOG}" >&2
  exit 1
fi
echo "[READY] Server is accepting connections (pid=${SERVER_PID})."

# Optional Linux perf attachment
PERF_BIN=""
if [[ "${ENABLE_PERF}" -eq 1 ]]; then
  if command -v perf >/dev/null 2>&1; then
    PERF_BIN="perf"
  else
    PERF_BIN="$(find /usr/lib/linux-tools -name perf -type f 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -z "${PERF_BIN}" ]]; then
    echo "[WARN] --perf requested, but 'perf' binary was not found; continuing without perf." >&2
  else
    echo "[PERF] Recording CPU callgraph via ${PERF_BIN} into ${OUT_DIR}/perf.data..."
    "${PERF_BIN}" record -F 99 -g --pid "${SERVER_PID}" -o "${OUT_DIR}/perf.data" >/dev/null 2>&1 &
    PERF_PID=$!
  fi
fi

echo ""
echo "[1/3] Running TCP loopback benchmark (127.0.0.1:${PORT})..."
"${CLIENT_BIN}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --threads "${THREADS}" \
  --duration "${DURATION}" \
  --width "${WIDTH}" \
  --height "${HEIGHT}" \
  --output-json "${OUT_DIR}/bench_tcp.json"

echo ""
if [[ -S "${UDS_PATH}" ]]; then
  echo "[2/3] Running Unix Domain Socket (copy) benchmark (${UDS_PATH})..."
  "${CLIENT_BIN}" \
    --uds "${UDS_PATH}" \
    --threads "${THREADS}" \
    --duration "${DURATION}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --output-json "${OUT_DIR}/bench_uds.json"
else
  echo "[2/3] Skipping UDS benchmark (${UDS_PATH} socket not active on this platform)."
fi

echo ""
if [[ -S "${UDS_PATH}" && "$(uname -s)" == "Linux" ]]; then
  echo "[3/3] Running UDS + POSIX SHM Zero-Copy benchmark (${SHM_NAME} via ${UDS_PATH})..."
  "${CLIENT_BIN}" \
    --uds "${UDS_PATH}" \
    --shm-name "${SHM_NAME}" \
    --threads "${THREADS}" \
    --duration "${DURATION}" \
    --width "${WIDTH}" \
    --height "${HEIGHT}" \
    --output-json "${OUT_DIR}/bench_shm.json"
else
  echo "[3/3] Skipping UDS + POSIX SHM Zero-Copy benchmark (Linux AF_UNIX/SHM not active on this platform)."
fi

if [[ -n "${PERF_PID}" ]] && kill -0 "${PERF_PID}" 2>/dev/null; then
  kill -INT "${PERF_PID}" 2>/dev/null || true
  wait "${PERF_PID}" 2>/dev/null || true
  PERF_PID=""
  if [[ -n "${PERF_BIN}" && -f "${OUT_DIR}/perf.data" ]]; then
    "${PERF_BIN}" report --stdio -i "${OUT_DIR}/perf.data" --percent-limit 1.0 \
      > "${OUT_DIR}/perf_report.txt" 2>/dev/null || true
    echo "[PERF] Saved summary report to ${OUT_DIR}/perf_report.txt"
  fi
fi

# Trigger graceful stop explicitly so we can display the server shutdown summary
kill -INT "${SERVER_PID}" 2>/dev/null || true
wait "${SERVER_PID}" 2>/dev/null || true
SERVER_PID=""

echo ""
echo "=== Server Log Tail (${SERVER_LOG}) ==="
tail -n 25 "${SERVER_LOG}" || true
echo ""
echo "Benchmark artifacts written to: ${OUT_DIR}/"
