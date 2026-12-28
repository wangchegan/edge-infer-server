# EdgeInferServer

[![CI](https://github.com/wangchegan/edge-infer-server/actions/workflows/ci.yml/badge.svg)](https://github.com/wangchegan/edge-infer-server/actions/workflows/ci.yml)

**纯 C++17 异步高并发边缘 AI 推理服务框架（零 Python/GIL 依赖）** — 面向嵌入式 Linux（ARM64 / Jetson Orin / RDK X5）与 x86_64 GPU 边缘计算节点，集成了 Linux `epoll` ET 非阻塞网络引擎、**三级本地 IPC（TCP Loopback / `AF_UNIX` UDS / POSIX `shm_open+mmap` 零拷贝 + `cudaHostRegister` 锁页 DMA）**、时间窗**动态合批调度（Dynamic Batching）**、**手写 CUDA 融合预处理 + CUDA YOLOv8 解码过滤核函数**，以及可插拔 **TensorRT 10（FP32 / FP16 / INT8 PTQ / 敏感层混合精度回退）** 与 **ONNX Runtime C++（CPU / CUDA EP）** 多后端管线。

---

## 1. 项目动机 (Motivation)

在早期地平线 RDK X5 双目视觉原型开发（Python 多线程/多进程运行 YOLOv8 检测与关键点推理）中，高并发端侧推理暴露出四个核心系统瓶颈：

1. **Python GIL 与进程间大帧拷贝开销**：单帧 640×640 BGR888 图像达 `1.23 MB`（`1.17 MiB`），经 TCP 回环或普通 Socket 在进程间传递存在多次内核拷贝与序列化抖动，P99 尾延迟高企。
2. **Batch=1 逐帧发射导致 GPU 利用率不足**：多路并发请求逐帧执行无法打满 Tensor Core，且无界队列在突发流量下易引发内存膨胀与雪崩。
3. **CPU 预处理与大张量 D2H 回传瓶颈**：CPU 逐帧 LetterBox + BGR2RGB + HWC2CHW 耗时约 `1.7–2.3 ms`，且 YOLOv8 输出 `[B, 84, 8400]`（`2.82 MB/帧`，即 `2.69 MiB/帧`）整块拷回 CPU 再遍历 67.2 万个类别分数耗时约 `0.87 ms`。
4. **全图 INT8 PTQ 精度坍塌缺少诊断与恢复闭环**：YOLOv8 Anchor-Free Detect/Pose Head（`/model.22`）输出稀疏且动态范围极大，直接跑 KL 熵校准会导致严重掉点。

**EdgeInferServer** 用纯 C++17 + CUDA 完整解决了上述 4 类问题，并在真实 **RTX 4060 Laptop (8 GB)** 与 **Ubuntu 22.04 / ARM64 QEMU** 上完成全链路量化实测：
- **端到端 IPC + 动态合批**：640×640 8 并发吞吐从 TCP `189.3 QPS` 提升至 **POSIX SHM 零拷贝 + Dynamic Batching `636.3 QPS`（3.36×）**，P99 延迟由 `65.58 ms` 压降至 **`15.53 ms`（-76.3%）**；
- **CUDA 前后处理融合**：预处理加速 **~10×**（`1.69–2.29 ms → 0.16 ms`），CUDA 解码过滤核函数将 D2H 流量由 `2.82 MB` 压缩至 **`< 4 KB` 均摊（-99.8%）**，后处理加速 **3.55×**（`0.867 → 0.244 ms`）；
- **INT8 掉点诊断与恢复**：从 `.calib` 缩放因子定位 Entropy2 截断问题，改用 **MinMax 校准 + `kOBEY_PRECISION_CONSTRAINTS` 敏感层回退 FP16**，将 `yolov8s` 检出匹配率从 `57.93%` 拉回 **`95.17%`**，将 `yolov8n-pose` 17 关键点 L2 误差从 `8.21 px` 骤降 **74.9%** 至 **`2.06 px`** 且提速至 **`457.2 QPS`**。

---

## 2. 系统架构 (Architecture)

```text
  +----------------------+   1) TCP IPv4 / 2) AF_UNIX UDS (copy)    +----------------------------------------------+
  |   Edge AI Clients    | =======================================> |         IpcNetServer (Platform Layer)        |
  |  (bench_client /     |   3) UDS 45B Control + POSIX SHM Arena   |  Linux: epoll ET + NONBLOCK + CLOEXEC        |
  |   Camera / Robot)    |      (shm_open + mmap + cudaHostRegister)|         64-bit conn tag + dual eventfd       |
  +----------------------+ <======================================= |         EMFILE idle_fd shedding + SHM Arena  |
                                                                    |  Win32: Winsock2 WSAPoll() Reactor           |
                                                                    +----------------------+-----------------------+
                                                                                           |
                                                                           FrameDecoder (Stream Resync + CRC32)
                                                                           + BufferPool / ShmArena Zero-Copy Wrap
                                                                                           v
                                                                    +----------------------------------------------+
                                                                    |       BoundedQueue<TaskItem> (MPMC)          |
                                                                    |  Backpressure: kRejectWhenFull | kDropOldest |
                                                                    |  Dynamic Batching: PopBatch(max_B, wait_us)  |
                                                                    +----------------------+-----------------------+
                                                                                           |
                                                                      InferScheduler (Worker Pool + CPU Affinity)
                                                                      Latency Percentiles + Avg Batch Size Stats
                                                                                           |
                               +-----------------------------------------------------------+-----------------------------------+
                               |                                                           |                                   |
                               v                                                           v                                   v
               +-------------------------------+                          +----------------------------------+   +-------------------------------+
               |     MockBackend (Always ON)   |                          |  OnnxRuntimeBackend (ORT 1.20)   |   |  TensorRTBackend (TRT 10.9)   |
               |  - Real CPU LetterBox         |                          |  - CPU / CUDA EP                 |   |  - Fused CUDA LetterBox       |
               |  - Sub-linear batch sim       |                          |  - Native Batched Run [B,3,H,W]  |   |  - Dynamic Batch [1..max_B]   |
               +-------------------------------+                          +----------------------------------+   |  - FP32 / FP16 / INT8 / Mixed |
                                                                                                                 |  - Entropy2 & MinMax Calib    |
                                                                                                                 +---------------+---------------+
                                                                                                                                 |
                                                                                                                                 v
                                                                                                                 +-------------------------------+
                                                                                                                 | CUDA YOLOv8 Decode Filter     |
                                                                                                                 | (<4 KB compact D2H + CPU NMS) |
                                                                                                                 | Det + 17/21-Kpt Pose + Drift  |
                                                                                                                 +-------------------------------+
```

---

## 3. 二进制通信协议与 POSIX SHM 零拷贝通道

协议采用小端序（Little-Endian）定长帧头 + 变长载荷 + 尾部 IEEE 802.3 CRC32，支持单连接全双工并发复用（通过 `seq_id` 乱序关联响应）。

### 3.1 帧结构 (Frame Layout)

| 字节偏移 | 长度 (Bytes) | 字段名 | 类型 | 说明 |
| :--- | :---: | :--- | :--- | :--- |
| `0..1` | 2 | `magic` | `uint16_t` | 帧同步魔数 `0x4549`（小端 `0x49, 0x45`） |
| `2` | 1 | `version` | `uint8_t` | 协议版本号，当前固定为 `1`（`kProtoVersion`） |
| `3` | 1 | `msg_type` | `uint8_t` | `1=InferRequest`, `2=InferResponse`, `3=Ping`, `4=Pong`, `5=Error`, **`6=ShmInferRequest`** |
| `4..7` | 4 | `seq_id` | `uint32_t` | 请求序列号，用于异步响应匹配 |
| `8..11` | 4 | `body_len` | `uint32_t` | 载荷字节数，上限默认 `32 MiB`（`kMaxFrameBodySize`） |
| `12..12+L-1` | `L` | `body` | `uint8_t[]` | 业务载荷 |
| `12+L..15+L` | 4 | `crc32` | `uint32_t` | 覆盖 `header[0..11] + body[0..L-1]` 的 IEEE 802.3 CRC32 |

### 3.2 POSIX 共享内存零拷贝协议 (`MsgType::kShmInferRequest = 6`)

- **仅允许本地 `AF_UNIX` 连接调用**（TCP 连接发送 `kShmInferRequest` 直接返回 `kNotSupported`）。
- **控制帧仅 29 字节载荷（整帧 45 字节）**：`slot_id(u32) | width(i32) | height(i32) | channels(i32) | format(u8) | data_bytes(u32) | generation(u64)`，相比直接发送 640×640 BGR 原始帧（`1,228,833 B`）将 Socket 流量减少 **27,300×**。
- **跨进程无锁槽位生命周期**：服务端通过 `shm_open + ftruncate + mmap(MAP_SHARED)` 创建 4 KB 对齐头部 + 固定槽位池，并尝试 `cudaHostRegister(..., cudaHostRegisterPortable)` 锁页以支持 GPU DMA 直传；客户端以 `__atomic_compare_exchange_n` 无锁抢占槽位并原地写入帧数据，服务端用携带 `shared_from_this()` 的自定义 deleter `PooledBufferPtr` 零拷贝包装该槽位，推理完成后在回包前自动原子释放槽位（即使客户端异常退出或队列背压拒单亦绝不泄漏槽位）。

---

## 4. 核心工程亮点 (Key Engineering Highlights)

1. **Linux `epoll` ET 生产级 Reactor (`src/network/epoll_server_linux.cpp`)**：
   - 64 位单调递增 `ev.data.u64` 连接标签彻底规避同批事件 FD 复用 ABA；
   - 双 `eventfd` 机制：Worker 完成后通过互斥响应队列（`ResponseSink`）+ `eventfd` 唤醒 Reactor 写回，`SIGINT/SIGTERM` 仅向退出 `eventfd` 写 8 字节（严格 async-signal-safe），优雅排空在途任务（`pending == 0`）；
   - 预留 `/dev/null` `idle_fd_` 在 `EMFILE` 耗尽时安全摘除连接防死循环，同时支持 TCP 半关闭保护与空闲连接超时清理。
2. **动态合批与背压调度 (`BoundedQueue::PopBatch` + `InferScheduler`)**：
   - `PopBatch(max_batch, max_wait_us)` 在有请求到达时即时凑批，达到 `max_batch` 或超过 `max_wait_us` 微秒立即触发单次批量 GPU 推理；
   - 双策略背压（`kRejectWhenFull` 保 SLA / `kDropOldest` 保实时流新鲜度）+ RAII 固定块 `BufferPool`（压测 100% 命中，0 次回退堆分配）。
3. **端到端 GPU 算子与 TensorRT 10 混合精度量化闭环**：
   - **融合 CUDA 预处理 (`preprocess_cuda.cu`)**：单 Kernel 融合双线性 LetterBox + BGR2RGB + `/255.0f` 归一化 + HWC2CHW；
   - **CUDA YOLOv8 解码过滤核函数 (`yolo_postprocess_cuda.cu`)**：2D Grid 并行遍历 `[B, C, 8400]`，GPU 侧完成置信度过滤、逆 LetterBox 映射与 `atomicAdd` 紧凑写出，D2H 拷贝量由 `2.82 MB/帧` 降至 `< 4 KB/帧`（COCO128 验证集均摊），200 轮循环压测与 CPU 路径累计检出框数 **100% 数值一致（1044/1044，均摊 ~5.2 框/帧）**；
   - **TensorRT 10.9 双校准器与敏感层回退 (`trt_backend.cpp`, `trt_calibrator.cpp`)**：同时实现 `IInt8EntropyCalibrator2` 与 `IInt8MinMaxCalibrator`，支持 `kOBEY_PRECISION_CONSTRAINTS` 按层名模式将敏感层钉死在 FP16（避免对融合 Conv+SiLU 强制 `setOutputType` 引发 tactic 冲突）。
4. **严格质量与跨平台验证**：
   - `-Wall -Wextra -Wpedantic` 0 警告编译；双模测试框架（自动适配 GTest / 零依赖轻量 Harness）；
   - 完整覆盖 **28 项单元测试/E2E + ASan/UBSan/LSan + ThreadSanitizer + `aarch64-linux-gnu` 交叉编译 & `qemu-aarch64` 用户态全量执行**。

---

## 5. 快速开始 (Quick Start)

### 5.1 编译与运行（Linux / WSL2 Ubuntu 22.04）

```bash
# 1. 安装基础 C++17 / OpenCV / ARM64 / QEMU 工具链
bash scripts/setup_wsl_ubuntu22.sh

# 2. 纯 C++17 零外部 SDK 编译 + 单测 + ASan + TSan + ARM64 QEMU 验证
make release && make test
make asan
make tsan
make cross-arm64

# 3. 开启全量 GPU 后端编译（CUDA 12.8 + TensorRT 10.9 + ONNX Runtime 1.20.1 GPU + OpenCV）
cmake -S . -B build-gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DEDGE_INFER_ENABLE_TRT=ON \
  -DEDGE_INFER_ENABLE_ORT=ON -DORT_ROOT=/opt/onnxruntime \
  -DEDGE_INFER_ENABLE_OPENCV=ON
cmake --build build-gpu -j"$(nproc)"
ctest --test-dir build-gpu --output-on-failure
```

### 5.2 量化对比、Batch 扫描与三级 IPC 压测

```bash
# 1. 导出动态 Batch YOLOv8s / YOLOv8n-pose ONNX（自动 onnxsim 简化与 ORT 校验）
python3 scripts/export_yolov8_onnx.py --model yolov8s.pt --imgsz 640 --output models/yolov8s.onnx

# 2. 一键对比 FP32 / FP16 / INT8(Entropy2) / INT8+FP16(MinMax + /model.22,/model.0 回退)
./build-gpu/edge_infer_quant_bench \
  --backend trt --model models/yolov8s.onnx \
  --engine-cache-prefix models/yolov8s \
  --calib-dir models/coco128_calib --calib-cache models/yolov8s_int8.calib \
  --images-dir models/coco128_val --fp16-layers /model.22,/model.0 \
  --compare-precisions --iters 200 --warmup 20

# 3. 扫描 Batch=1/2/4/8 吞吐-延迟帕累托曲线
./build-gpu/edge_infer_quant_bench \
  --backend trt --precision fp16 --model models/yolov8s.onnx \
  --engine-cache models/yolov8s_fp16_b8.engine --images-dir models/coco128_val \
  --batch-sizes 1,2,4,8 --iters 150 --warmup 20

# 4. 一键跑完 TCP / UDS / UDS+POSIX SHM 三级 IPC + 动态合批端到端压测
bash scripts/run_bench.sh \
  --build-dir build-gpu --backend trt --precision fp16 \
  --model models/yolov8s.onnx --engine-cache models/yolov8s_fp16_b8.engine \
  --workers 2 --max-batch 4 --batch-wait-us 1500 --shm-slots 32 \
  --threads 8 --duration 5
```

---

## 6. RTX 4060 真实硬件基准测试报告 (Verified Benchmarks)

- **实测平台**：AMD Ryzen 9 7940HX（WSL2 分配 12 核 / 8 GB RAM）| **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, Ada SM 89)** | Driver `577.00` | Ubuntu 22.04.5 LTS（Linux 6.18 WSL2）| CUDA `12.8.93` | TensorRT `10.9.0.34` | cuDNN `9.29` | ONNX Runtime `1.20.1` GPU SDK
- **评测数据**：真实 **COCO128** 数据集严格切分为 **100 张 INT8 校准集**（`coco128_calib`）+ **28 张独立验证集**（`coco128_val`，零泄漏），输入 `640×640 BGR888`（`1.23 MB/帧`，即 `1.17 MiB/帧`）。

### 6.1 端到端三级 IPC + 动态合批并发性能（TensorRT FP16，2 Worker × 8 并发客户端，5s/组）

| 架构阶段 | 配置 | 总请求 / 成功 | 错误 / 拒载 | 吞吐 (QPS) | Mean (ms) | P50 (ms) | P99 (ms) | 相对 TCP 基线 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. TCP Loopback** (`127.0.0.1`) | `max_batch=1` | 954 / 954 | 0 / 0 | 189.3 | 39.03 | 38.31 | 65.58 | 1.00× |
| **2. AF_UNIX UDS** (内核拷贝) | `max_batch=1` | 1651 / 1651 | 0 / 0 | 328.7 | 21.80 | 21.49 | 31.62 | **1.74×** (p99 -51.8%) |
| **3. UDS + POSIX SHM 零拷贝** (`cudaHostRegister=true`) | `max_batch=1` | 2167 / 2167 | 0 / 0 | 431.8 | 18.49 | 18.34 | 23.37 | **2.28×** (p99 -64.4%) |
| **4. UDS + POSIX SHM 零拷贝 + 动态合批** | `max_batch=4, wait=1.5ms` | **3188 / 3188** | **0 / 0** | **636.3** | **12.57** | **12.45** | **15.53** | **3.36× (p99 -76.3%)** |

> **关键系统洞察**：当 IPC 仍受限于 TCP/UDS 大帧拷贝时（到包速率仅 164–308 QPS），开启 `1.5 ms` 合批等待窗反而会轻微拉高尾延迟；**唯有先通过 POSIX SHM 零拷贝打通 IPC 瓶颈，请求到达率足以快速填满 Batch=4，动态合批才能释放全部红利**（吞吐再涨 **+47.4%**，P99 延迟反降 **-33.6%**），且服务退出时 `pending=0`、BufferPool 0 次回退堆分配。

### 6.2 多后端与量化精度实测（`yolov8s` 80 类检测 & `yolov8n-pose` 17 关键点）

#### A. YOLOv8s (`640×640`, 28 张真实 COCO128 独立验证集, 200 iters)

| Backend / Precision | 模型/引擎体积 | 预处理 (ms) | 推理 (ms) | 后处理 (ms) | 端到端均值 (ms) | P99 (ms) | QPS | 相对 ORT-CPU | Match Rate | Mean IoU | Score MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ONNX Runtime (CPU, 4T) | 43 MB (.onnx) | 2.286 (CPU) | 72.680 | 0.397 | 75.364 | 127.242 | 13.3 | 1.0× | — | — | — |
| ONNX Runtime (CUDA FP32) | 43 MB (.onnx) | 1.688 (CPU) | 8.019 | 0.581 | 10.288 | 12.584 | 97.2 | 7.3× | — | — | — |
| TensorRT 10.9 (FP32) | 66 MB | 0.158 (CUDA) | 4.229 | 0.234 | 4.721 | 6.142 | 211.8 | 15.9× | 100.00% | 1.0000 | 0.0000 |
| **TensorRT 10.9 (FP16)** | **25 MB (-62%)** | **0.169 (CUDA)** | **2.040** | **0.209** | **2.506** | 3.973 | **399.0** | **30.0×** | **100.00%** | **0.9983** | **0.0013** |
| TensorRT 10.9 (全图 INT8, Entropy2) | 16 MB (-76%) | 0.167 (CUDA) | 1.610 | 0.201 | 2.061 | 3.243 | 485.1 | 36.5× | **57.93% ⚠️** | 0.9208 | **0.1783 ⚠️** |
| **TensorRT 10.9 (INT8+FP16, MinMax+OBEY)** | **18 MB (-73%)** | **0.161 (CUDA)** | **2.046** | **0.216** | **2.516** | 4.048 | **397.5** | **29.9×** | **95.17% (+37.2pp)** | **0.9660** | **0.0477 (-73%)** |

#### B. YOLOv8n-pose (`640×640`, 17 关键点, 28 张独立 COCO128 验证集, 200 iters)

| Precision | 引擎体积 | 预处理 (ms) | 推理 (ms) | 后处理 (ms) | 均值 (ms) | QPS | 加速比 | Match Rate | Mean IoU | Score MAE | 关键点 L2 (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 | 25 MB | 0.172 | 2.875 | 0.179 | 3.326 | 300.7 | 1.00× | 100.00% | 1.0000 | 0.0000 | 0.00 |
| FP16 | 12 MB (-52%) | 0.163 | 1.874 | 0.178 | 2.301 | 434.7 | 1.45× | 100.00% | 0.9954 | 0.0005 | 0.29 |
| 全图 INT8 (Entropy2) | 8.2 MB (-67%) | 0.168 | 1.842 | 0.189 | 2.294 | 435.9 | 1.45× | 81.48% ⚠️ | 0.9088 | 0.1012 | **8.21 ⚠️** |
| **INT8+FP16 (MinMax+OBEY)** | **9.9 MB (-60%)** | **0.156** | **1.845** | **0.148** | **2.187** | **457.2** | **1.52×** | **88.89%** | **0.9712** | **0.0345 (-66%)** | **2.06 (-74.9%)** |

> **INT8 掉点根因剖析（真实 `.calib` 缩放因子证据）**：
> 解析全图 `Entropy2` 生成的 `yolov8s_int8.calib` 发现两处关键动态范围截断：
> 1. `/model.22/Sigmoid_output_0` 的 IEEE-754 scale 为 `0x3b2f83db`（`×127 ≈ 0.340`）— 因 8400×80 中 99.9% 为低分背景框，KL 散度直方图直接把高置信度前景截断在 `0.34`；
> 2. `images` 输入层 scale 为 `0x3b678f1e`（`×127 ≈ 0.449`）— LetterBox 灰边占比拉偏了 KL 阈值。
>
> 切换 **`IInt8MinMaxCalibrator`** 后，两个张量动态范围精确恢复至 `0x3c0053b6 × 127 ≈ 0.995`（`0.9947`）和 `0x3c010206 × 127 = 1.000`；配合 **`BuilderFlag::kOBEY_PRECISION_CONSTRAINTS`** 将 `/model.22` Detect/Pose Head 与首层 `/model.0` 钉死在 FP16（且不强设融合层 `setOutputType` 避免 tactic 冲突），成功救回精度并保住高吞吐。

### 6.3 CUDA 算子优化 A/B 实测（`yolov8s` FP16，28 张真实 COCO 图）

| 优化模块 | 优化前 (CPU 路径) | 优化后 (手写 CUDA Kernel) | 提升幅度 | 数值一致性 |
| :--- | :---: | :---: | :---: | :---: |
| **LetterBox 预处理** (`640×640`) | `1.688–2.286 ms` | **`0.151–0.216 ms`** | **~10× 提速** | 对齐 |
| **YOLOv8 解码过滤后处理** | `0.867 ms` (D2H `2.82 MB` + CPU 全扫描) | **`0.244 ms`** (GPU `atomicAdd` 过滤, D2H `< 4 KB`) | **3.55× 提速 / D2H -99.8%** | **1044 vs 1044 框 (100%)** |
| **单帧端到端吞吐** (`FP16`) | `3.417 ms` (`292.6 QPS`) | **`2.630 ms` (`380.2 QPS`)** | **单帧 QPS +30.0%** | **完全一致** |

### 6.4 Dynamic Batching 吞吐-延迟帕累托曲线（`yolov8s` 640×640，Batch = 1, 2, 4, 8）

| Batch Size | TensorRT FP16 Batch 总耗时 (ms) | TRT 单帧均摊 (ms) | TRT P99 (ms) | **TRT QPS (img/s)** | TRT 相对 B=1 | ONNX Runtime CUDA QPS | TRT vs ORT-CUDA |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 3.119 | 3.119 | 4.514 | **320.6** | 1.00× | 97.4 | 3.29× |
| **2** | 3.703 | 1.851 | 5.232 | **540.1** | 1.68× | 123.1 | 4.39× |
| **4 (甜点)** | 6.400 | **1.600** | 8.170 | **625.0** | **1.95×** | 126.2 | **4.95×** |
| **8** | 13.263 | 1.658 | 14.678 | 603.2 | 1.88× | 129.0 | 4.68× |

> Batch=4 吃满 RTX 4060 Tensor Core 达到吞吐峰值 **`625.0 QPS`**（为 ORT-CUDA 的 **4.95×**、ORT-CPU 的 **47.0×**）；Batch=8 触及 128-bit 显存带宽上限导致单帧成本轻微反弹而 P99 翻倍，工程上推荐配置 `--max-batch 4 --batch-wait-us 1500`。

### 6.5 端侧小 LLM 量化与 KV Cache 实测（`Qwen2.5-1.5B-Instruct` / `llama.cpp` CUDA 12.8 SM89）

为补齐「传统 CV 小模型 + 端侧小 LLM/VLM」的完整部署能力，项目新增可选模块 `edge_infer_llm_bench`（`-DEDGE_INFER_ENABLE_LLAMA=ON`），并内置零依赖 GQA KV Cache 理论估算器（`llm_metrics`）及 `cudaMemGetInfo` 显存生命周期遥测，在同机 RTX 4060 Laptop (8 GB) 开启 FlashAttention 实测：

#### A. 权重压缩对比（`ctx=2048`, `prompt=256`, `gen=128`, `KV=f16`, 5 iters, `ngl=99`）

| 模型 / 量化 | GGUF 体积 | Weights ΔVRAM (MiB) | Ctx+KV ΔVRAM (MiB) | Peak ΔVRAM (MiB) | TTFT (ms) | Prefill (tok/s) | TPOT Mean / P99 (ms) | **Decode (tok/s)** | `llama-bench` 复核 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-1.5B FP16** | `3.31 GiB` | `2946.0` | `360.0` | **`3338.0`** | `35.25` | `7262.0` | `15.04 / 18.15` | **`66.5` (1.00×)** | `63.25 ± 0.25` |
| **Qwen2.5-1.5B Q8_0** | `1.76 GiB` | `1566.0` (-46.8%) | `356.0` | **`1926.0` (-42.3%)** | `25.74` | `9945.2` | `8.79 / 10.78` | **`113.7` (1.71×)** | `114.51 ± 2.10` |
| **Qwen2.5-1.5B Q4_K_M** | `1.04 GiB` | `936.0` (-68.2%) | `356.0` | **`1296.0` (-61.2%)** | `27.17` | `9421.1` | **`5.46 / 7.45`** | **`183.1` (2.75×)** | `170.33 ± 6.53` |

> **瓶颈剖析（为什么 INT4 让 Decode 提速 2.75× 而 Prefill 仅 ~1.3×）**：Decode 阶段 `batch=1` 逐 token 搬运全量权重，属典型 **Memory-Bandwidth Bound**（按实测 `权重 × tok/s` 计算有效带宽达 `180–205 GB/s`，约占 RTX 4060 Laptop GDDR6 理论峰值 `256 GB/s` 的 70–80%），权重体积压缩近 3× 直接换来近 3× Decode 吞吐提升；Prefill 阶段大矩阵并行计算属 **Compute Bound**，收益主要来自更低的权重读取开销与 Ada Tensor Core。

#### B. KV Cache 量化与长上下文显存实测（`Q4_K_M`, `prompt=512`, `gen=128`, FlashAttention ON）

| KV Type | `ctx=2048` 实测 Ctx+KV (MiB) | `ctx=8192` 实测 Ctx+KV (MiB) | 实测 Δ(`+6144 tok`) | 理论 Δ（GQA 公式） | `ctx=8192` Decode (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`f16`** | `356.0` (理论 `56.0`) | `524.0` (理论 `224.0`) | **`+168.0 MiB`** | **`+168.0 MiB`** | **`156.9`** |
| **`q8_0`** | `338.0` (理论 `29.8`) | `430.0` (理论 `119.0`) | **`+92.0 MiB` (-45.2%)** | **`+89.3 MiB` (-46.9%)** | `146.8` |
| **`q4_0`** | `324.0` (理论 `15.8`) | `374.0` (理论 `63.0`) | **`+50.0 MiB` (-70.2%)** | **`+47.3 MiB` (-71.9%)** | `154.9` |

> **工程结论**：`Qwen2.5-1.5B-Instruct` 采用 GQA（`28 层, 2 KV heads, head_dim=128`），单 token KV 在 `f16` 下占 `28 KiB`、`q8_0` 占 `14.875 KiB`、`q4_0` 占 `7.875 KiB`；实测 `ctx: 2048 → 8192` 的显存增量与理论公式吻合至 MB 级（固定计算图 Scratchpad 约 `300–308 MiB`）。长上下文或高并发多槽位场景下 `q4_0` KV 可削减 **70%+** 增量显存且保持几乎无损的 Decode 吞吐；短上下文（`ctx=2048`）下因反量化开销略慢于 `f16` KV（`146.3 vs 164.7 tok/s`）。

*(注：若在 `build-gpu` 开启 `-DEDGE_INFER_ENABLE_LLAMA=ON -DLLAMA_ROOT=/opt/llama.cpp` 即可一键复现上述实测；默认关闭，不影响无 GPU 环境编译与 CI。)*

### 6.6 质量与跨平台验证矩阵

| 检查项 | 命令 | 实测结果 |
| :--- | :--- | :---: |
| 全量 GPU + `llama.cpp` 编译 + GTest（协议 / 并发 / CUDA 后处理 / 动态合批 / POSIX SHM / LLM KV） | `ctest --test-dir build-gpu` | **PASSED (31/31, 0 warnings)** |
| AddressSanitizer + UBSan + LeakSanitizer | `make asan` | **PASSED (31/31, 0 leaks)** |
| ThreadSanitizer（无数据竞争验证） | `make tsan` | **PASSED (31/31, 0 races)** |
| ARM64 (`aarch64-linux-gnu`) 交叉编译 + ELF64 校验 + `qemu-aarch64` 执行 | `make cross-arm64` | **PASSED (31/31 under QEMU)** |

---

## 7. 项目目录结构 (Project Layout)

```text
edge_infer_server/
├── CMakeLists.txt
├── Makefile
├── README.md
├── .github/workflows/ci.yml              # Release + ASan/UBSan + TSan + ARM64 QEMU CI
├── cmake/
│   └── aarch64-toolchain.cmake           # ARM64 Linux 交叉编译工具链
├── include/edge_infer/                   # 公共头文件（零 CUDA/TRT/ORT 头文件泄露）
│   ├── bounded_queue.hpp                 # 双策略背压 + PopBatch 动态合批并发队列
│   ├── buffer_pool.hpp                   # RAII 固定块内存池（支持 Pinned Memory）
│   ├── infer_backend.hpp                 # 插件化多后端接口（单帧 + InferBatch）
│   ├── llm_metrics.hpp                   # GQA KV Cache 理论估算器与 LLM 基准数据结构
│   ├── logger.hpp                        # 线程安全轻量日志器
│   ├── preprocess.hpp                    # CPU / CUDA LetterBox 预处理接口
│   ├── protocol.hpp                      # 二进制帧编解码、kShmInferRequest 与流式 FrameDecoder
│   ├── scheduler.hpp                     # 多 Worker 动态合批调度器、CPU 绑核与分位统计
│   ├── server.hpp                        # 跨平台网络与 SHM 服务端接口
│   ├── shm_pool.hpp                      # POSIX 共享内存零拷贝 Arena（shm_open+mmap+cudaHostRegister）
│   ├── types.hpp                         # 核心数据结构与状态码
│   └── yolo_postprocess.hpp              # YOLOv8 Det/Pose 解码、CUDA 候选过滤与 Drift 评估
├── src/
│   ├── apps/                             # edge_infer_server / bench_client / trt_quant_bench / llm_bench
│   ├── backend/                          # Mock / ORT / TensorRT + Entropy2 & MinMax Calibrators
│   ├── engine/                           # InferScheduler 动态合批实现
│   ├── llm/                              # 纯 C++17 GQA KV Cache 估算与报表格式化
│   ├── network/                          # Linux epoll ET + POSIX SHM Arena & Win32 Winsock2
│   ├── postprocess/                      # CPU YOLOv8 NMS + CUDA Decode Filter Kernel
│   ├── preprocess/                       # CPU Bilinear LetterBox + CUDA Fused Kernel
│   └── protocol/                         # CRC32、流式解码与 SHM 控制帧编解码
├── scripts/
│   ├── setup_wsl_ubuntu22.sh             # WSL2 Ubuntu 22.04 环境与 SDK 安装指南
│   ├── export_yolov8_onnx.py             # YOLOv8 动态 ONNX 导出、onnxsim、ORT 校验与校准集生成
│   ├── run_bench.sh                      # TCP / UDS / UDS+SHM 三级端到端压测与 perf/nsys 采集
│   └── run_cross_build.sh                # ARM64 交叉编译、ELF 校验与 QEMU 单测执行
└── tests/
    ├── test_framework.hpp                # GTest / 零依赖轻量双模测试框架
    ├── test_protocol.cpp                 # CRC32、粘包、1B 分片、错包恢复、防 OOM、SHM 描述符
    ├── test_concurrency.cpp              # BufferPool 压测、BoundedQueue 背压与 PopBatch 合批超时
    ├── test_yolo_postprocess.cpp         # LetterBox、Det/Pose 解码、CUDA 候选一致性和 Drift 测试
    ├── test_scheduler_and_e2e.cpp        # 动态合批调度、TCP 乱序分片与 Linux UDS+POSIX SHM 零拷贝 E2E
    └── test_llm_metrics.cpp              # Qwen2.5 GQA KV Cache 量化公式与报表格式化单测
```
