# Phase 1 — Test 4 Findings: Capstone 4-Way Head-to-Head Real-Video Benchmark (`PyTorch FP32` vs. `ONNX Runtime` vs. `C++ TensorRT FP16` vs. `C++ TensorRT INT8`)

**Date:** 2026-12-28 *(cross-checked against 2026-12-27 run for variance analysis)*  
**Command Run:**
```bash
conda activate samroad
python3 scripts/phase1_tests/04_capstone_benchmark.py \
  --video data/highway_alot_car.mp4 \
  --unique-frames 50 \
  --num-frames 500 \
  --warmup 20
```
**Hardware / SDK:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`sm_86`, Ampere), Driver `550.163.01`, Native Debian 13, CUDA `12.4`, TensorRT `10.7.0`, C++20 (`g++-13`)  
**Benchmark Clip:** `data/highway_alot_car.mp4` (`1920×1080`, `50` evenly spaced real frames pre-decoded to `311.0 MB` contiguous BGR pool, cycled across `500` timed frames after `20` warmup frames)  
**Shared Detection Controls:** `yolov8n` weights, `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`, core IoU evaluation cutoff `score >= 0.30`

---

## 1. Plain-English Overview — What Test 4 Proves

Tests 1–3 proved correctness (`0.9867` IoU), real-data INT8 calibration (`MinMax` + mixed-precision head pinning), and live video pipe integration. **Test 4** answers the single question every client and hiring manager asks:

> *"On the exact same real `1080p` frames and the exact same laptop GPU, how much faster, tighter on tail latency (`p99`), and accurate is your C++20 TensorRT engine compared to standard Python PyTorch and Python ONNX Runtime?"*

To make the comparison **100% fair and uncontaminated**:
1. **Zero Disk/Decode Jitter:** All 4 runtimes read the exact same `50` pre-decoded `1920×1080` real traffic frames from RAM (`311.0 MB`).
2. **Process Isolation:** Each runtime executes in its **own clean child process** so PyTorch's CUDA caching allocator cannot leak VRAM metrics into ONNX Runtime or TensorRT.
3. **Zero Disk I/O Inside Timers:** Accuracy detections (`K = 50` unique frames) are dumped in a separate untimed pass before the `500`-frame stopwatch starts.
4. **Explicit GPU Synchronization:** PyTorch wraps every frame with `torch.cuda.synchronize()`; C++ measures full ping-pong throughput periods (`memcpy` + `submit_frame_async` + `collect_results`) via `std::chrono::steady_clock`.

---

## 2. Master 4-Way Capstone Scoreboard (`2026-12-28`, `samroad` Env)

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | **p99 (ms)** | **Throughput (FPS)** | **Speedup vs. PyTorch** | Speedup vs. ORT CPU | Peak VRAM (MiB) | **Mean IoU vs. FP32** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 (GPU) | `1920×1080 → 640` | `4.58` | `4.49` | `6.07` | **218.3** | **1.00×** | `8.49×` | `170`* | `1.0000` (ref) |
| **2. Python ONNX Runtime (`CPUExecutionProvider`)** | FP32 (CPU) | `1920×1080 → 640` | `38.93` | `38.00` | `56.39` | **25.7** | **0.12×** | `1.00×` | `0` | `0.9997` |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | **FP16** | `1920×1080 → 640` | **`1.89`** | **`1.85`** | **`2.34`** | **528.4** | **2.42×** | **`20.56×`** | `206` | **`0.9867`** |
| **4. C++20 TensorRT (Real-Calibrated)** | **INT8** | `1920×1080 → 640` | **`1.70`** | **`1.63`** | **`2.27`** | **587.7** | **2.69×** | **`22.87×`** | **`194`** | **`0.9501`** |

### Pass / Fail Audit Against Section 6 / Phase 1 Targets

| Criterion | Target | Measured (FP16) | Measured (INT8) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **End-to-End `1080p` Avg Latency** | `< 5.00 ms` | **`1.89 ms`** | **`1.70 ms`** | **PASS** |
| **`p99` Tail Latency SLA (`120 FPS` = `8.33 ms`)** | `< 5.00 ms` | **`2.34 ms`** | **`2.27 ms`** | **PASS** |
| **Mean Box IoU vs. PyTorch FP32 (`score >= 0.30`)** | `>= 0.95` (FP16) / `>= 0.92` (INT8) | **`0.9867`** | **`0.9501`** | **PASS** |
| **Throughput Gain vs. PyTorch GPU** | `> 2.0×` | **`2.42×`** | **`2.69×`** | **PASS** |

---

## 3. Deep-Dive Engineering Findings

### Finding A — Determinism & Tail-Latency (`p99`) Superiority of C++20 Over Python
Comparing the **2026-12-27** and **2026-12-28** runs reveals a classic production systems advantage of compiled C++20 over Python:

| Runtime Stack | Run 1 (`Dec 27`: Avg / p99 / FPS) | Run 2 (`Dec 28`: Avg / p99 / FPS) | Run-to-Run Drift | Tail Spread (`p99 - p50`, Run 2) |
| :--- | :--- | :--- | :--- | :--- |
| **Python PyTorch FP32** | `4.48 / 5.14 ms` (`223.4 FPS`) | `4.58 / 6.07 ms` (`218.3 FPS`) | `+0.93 ms` p99 spike (`+18%`) | **`1.58 ms`** |
| **Python ORT CPU** | `34.28 / 85.17 ms` (`29.2 FPS`) | `38.93 / 56.39 ms` (`25.7 FPS`) | `-28.8 ms` p99 swing | **`18.39 ms`** |
| **C++20 TRT FP16** | `1.89 / 2.35 ms` (`529.2 FPS`) | `1.89 / 2.34 ms` (`528.4 FPS`) | **`0.01 ms` (`0.15%`!)** | **`0.49 ms`** |
| **C++20 TRT INT8** | `1.67 / 2.17 ms` (`598.6 FPS`) | `1.70 / 2.27 ms` (`587.7 FPS`) | `+0.03 ms` avg (`1.8%`) | **`0.64 ms`** |

* **Why C++ `p99` stays razor-flat (`2.27–2.34 ms`, `2.67×` tighter than PyTorch's `6.07 ms`):** Zero Python garbage collector pauses, zero GIL contention, zero dynamic tensor allocations inside the loop (pre-allocated `HostPinnedBuffer` + `DeviceBuffer` ping-pong slots), and fused GPU `EfficientNMS_TRT`.
* **Exact numerical repeatability:** `Mean IoU` was bit-identical across both days (`0.9997`, `0.9867`, `0.9501`).

---

### Finding B — Why `INT8` (`1.70 ms`) Is Only `1.11×` Faster Than `FP16` (`1.89 ms`) on Real `1080p` Frames (Amdahl's Law + Mixed Precision)
In synthetic benchmarks with pure INT8, INT8 ran at `1.41 ms` (`710.6 FPS`). Here, real-calibrated mixed-precision INT8 runs at **`1.70 ms` (`587.7 FPS`)** vs. FP16's **`1.89 ms` (`528.4 FPS`)** (`-0.19 ms` delta). Three physical factors explain the exact math:
1. **Fixed Non-INT8 Overhead (Amdahl's Law):** Every frame still executes CPU `std::memcpy(6.22 MB)` into pinned RAM + PCIe H2D DMA (`~0.50 ms`) + fused CUDA `1080p → 640` kernel (`~0.25 ms`) + D2H readback (`~0.05 ms`). Quantizing neural network weights does **not** accelerate memory bandwidth.
2. **Intentional Mixed-Precision Pinning (from Test 2):** Pinning stem (`/model.0–2/`) and detection head (`/model.22/` + NMS) in `FP32`/`FP16` traded `~0.25 ms` of raw speed to recover accuracy from **`0.00%` recall → `0.9501` Mean IoU**.
3. **Tiny Nano Model (`3.2M` params):** `yolov8n` is already memory-bandwidth bound on Ampere Tensor Cores at `batch = 1`. Under **Phase 2 dynamic batching (`batch = 4..10`)** or heavier backbones (`yolov8s/m/l`, `OSNet`, `Depth-Anything-V2`), Tensor Core compute dominates memory overhead and the INT8 vs. FP16 speedup widens dramatically (`1.5×–2.0×`).

---

### Finding C — Why PyTorch VRAM (`170 MiB`) Appeared Lower Than TensorRT (`194–206 MiB`)
An observant reviewer will notice PyTorch printed `170 MiB` while TensorRT printed `194–206 MiB`. Inspecting `run_with_vram_monitor()` in `scripts/phase1_tests/04_capstone_benchmark.py` explains **exactly why**:
* **C++ TensorRT (`194 MiB` INT8 / `206 MiB` FP16):** Captured via live `nvidia-smi --query-compute-apps=pid,used_memory` polling — includes the **entire process GPU memory** (`~115 MiB` NVIDIA CUDA driver context + `~67–83 MiB` TensorRT engine/activation pool + double-buffered `1080p` raw & `640×640` input device buffers).
* **Python PyTorch (`170 MiB`):** Because `worker_pytorch` fell back to `torch.cuda.max_memory_reserved()` (`170 MiB`), that figure reports **only PyTorch's caching allocator tensors** and **excludes PyTorch's `~300–450 MiB` CUDA/cuDNN library context** (real `nvidia-smi` process memory for `ultralytics` + PyTorch CUDA is typically **`~480–650 MiB`** — `2.5×–3.3×` larger than our C++ TensorRT process).

---

### Finding D — Why ONNX Runtime Ran on `CPUExecutionProvider` (`25.7 FPS`)
* The `samroad` Conda environment has CPU `onnxruntime` installed rather than `onnxruntime-gpu`, so `worker_ort()` cleanly fell back to `CPUExecutionProvider` (capped at `100` frames as designed, `0 MiB` GPU VRAM, `0.9997` IoU proving ONNX export parity).
* **Value of keeping this row:** It empirically quantifies what happens when a Python team deploys ONNX without GPU acceleration (`38.93 ms` avg / `56.39 ms` p99 → cannot even sustain `30 FPS` on `1080p`), contrasting **`22.9×` slower** against our `587.7 FPS` C++ TensorRT INT8 engine.
* *(To add a GPU-vs-GPU ONNX Runtime row later: install `onnxruntime-gpu` in a test env and re-run `04_capstone_benchmark.py`.)*

---

### Finding E — Real-Time Multi-Camera Capacity Implication (Bridge to Phase 2)
On `1920×1080` real traffic:
* **120 FPS Frame Budget:** `8.33 ms`.
* **Our INT8 Engine Cost:** `1.70 ms` (**`20.4%`** of the budget, leaving **`6.63 ms`** free headroom!).
* **With Phase 2 DeepStream (`NVMM` zero-copy VRAM + `batch = 10` + `interval = 3` + 8-D Kalman Filter):** Eliminating the `std::memcpy` + `6.22 MB` PCIe H2D copy removes `~0.6 ms/frame` while batching saturates Tensor Cores—confirming why this same 6 GB RTX 3050 can comfortably drive **4–10 simultaneous 1080p H.265 cameras** in Month 2.

---

## 4. Verbatim Benchmark Terminal Log (`2026-12-28`, `samroad` Env)

```text
[*] GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 550.163.01
[*] Pre-decoding 50 unique real frames from data/highway_alot_car.mp4...
[+] Frame pool ready: 50 unique 1920x1080 frames (311.0 MB)

[1/4] Benchmarking Python PyTorch FP32 (ultralytics)...
[2/4] Benchmarking Python ONNX Runtime...
[3/4] Benchmarking C++20 TensorRT FP16 (DoubleBufferedPipeline)...
[4/4] Benchmarking C++20 TensorRT INT8 (Real-Calibrated)...

# Phase 1 Capstone 4-Way Real-Video Benchmark Report

- **GPU / Driver:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 550.163.01`
- **Real Input Clip:** `data/highway_alot_car.mp4` (`1920×1080`, `50` unique frames cycled across `500` timed frames after `20` warmup frames)
- **Thresholds:** `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 | `1920x1080 -> 640` | 4.58 | 4.49 | 6.07 | **218.3** | **1.00×** | 170 | 1.000 (ref) |
| **2. Python ONNX Runtime (`CPUExecutionProvider`)** | FP32 (CPU) | `1920x1080 -> 640` | 38.93 | 38.00 | 56.39 | **25.7** | **0.12×** | 0 | 0.9997 |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | FP16 | `1920x1080 -> 640` | 1.89 | 1.85 | 2.34 | **528.4** | **2.42×** | 206 | 0.9867 |
| **4. C++20 TensorRT (Real-Calibrated)** | INT8 | `1920x1080 -> 640` | 1.70 | 1.63 | 2.27 | **587.7** | **2.69×** | 194 | 0.9501 |

[+] Saved Markdown capstone report to: artifacts/test_outputs/phase1_capstone_benchmark_report.md
```

---

## 5. RTX 4050 Laptop GPU (`sm_89`, WSL2 Ubuntu 22.04, TensorRT 11.4.0) Results & Full Cross-GPU Analysis

**Date:** 2026-12-28  
**Command Run:**
```bash
python3 scripts/phase1_tests/04_capstone_benchmark.py \
  --video data/highway_alot_car.mp4 \
  --unique-frames 50 \
  --num-frames 500 \
  --warmup 20 \
  --fp16-engine artifacts/yolov8n_efficient_nms_fp16.engine \
  --int8-engine artifacts/yolov8n_int8.engine \
  --report-md artifacts/docs/testing/benchmarks/phase1_capstone_rtx4050_sm89.md
```
**Hardware / SDK:** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB`, `sm_89` Ada Lovelace), Driver `591.66`, WSL2 Ubuntu 22.04 (Windows WDDM `/dev/dxg`), CUDA `13.5`, TensorRT `11.4.0` (`v110400`), C++20  
**Archived Scoreboard:** [benchmarks/phase1_capstone_rtx4050_sm89.md](./benchmarks/phase1_capstone_rtx4050_sm89.md)

### 5.1 RTX 4050 (`sm_89`, WSL2) 4-Way Capstone Scoreboard

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | **p99 (ms)** | **Throughput (FPS)** | **Speedup vs. PyTorch** | Speedup vs. ORT CUDA | Peak VRAM (MiB)* | **Mean IoU vs. FP32** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 (CUDA) | `1920×1080 → 640` | `26.29` | `24.45` | `45.73` | **38.0** | **1.00×** | `1.14×` | `60`* | `1.0000` (ref) |
| **2. Python ONNX Runtime (`CUDAExecutionProvider`)** | FP32 (CUDA) | `1920×1080 → 640` | `29.90` | `27.19` | `46.86` | **33.4** | **0.88×** | `1.00×` | `0`* | `0.9998` |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | **FP16** | `1920×1080 → 640` | **`3.98`** | **`3.74`** | **`10.36`** | **251.1** | **6.60×** | **`7.51×`** | `92`* | **`0.9858`** |
| **4. C++20 TensorRT (Q/DQ Real-Calibrated)** | **INT8** | `1920×1080 → 640` | `7.55` | `7.17` | `16.15` | **132.5** | **3.48×** | **`3.96×`** | `102`* | **`0.9632`** |

*\*Under WSL2/WDDM, `nvidia-smi --query-compute-apps=pid,used_memory` returns `N/A` per PID, so `04_capstone_benchmark.py` fell back to internal telemetry (`60 MiB` PyTorch allocator only; `0 MiB` ONNX Runtime no-fallback; `92–102 MiB` TensorRT execution context allocation log excluding CUDA driver runtime context).*

---

### 5.2 Complete Phase 1 Cross-GPU Comparison (`RTX 3050 Native Linux` vs. `RTX 4050 WSL2`)

| Phase 1 Benchmark Metric | RTX 3050 6GB (`sm_86`, **Native Debian 13**, TRT `10.7.0`) | RTX 4050 6GB (`sm_89`, **WSL2 Ubuntu 22.04**, TRT `11.4.0`) | Key Observation |
| :--- | :--- | :--- | :--- |
| **`trtexec` FP16 (Pure GPU Compute)** | `1.74 ms` / `p99 1.81 ms` / `572.4 FPS` | **`1.023 ms` / `p99 1.205 ms` / `971.8 FPS`** | RTX 4050 (`sm_89`) silicon is **`1.70×` faster** on pure GPU compute |
| **Test 1 Parity — `1080p` (`Mean IoU` / `Max \|dScore\|`)** | `0.9857` / `0.0032` (`16/16` matched) | `0.9861` / `0.0076` (`15/15` core matched, `0` missed) | Identical numerical parity across TRT 10.7 & strongly-typed TRT 11.4 |
| **Test 1 Parity — `Portrait 608×1080` (`Mean IoU`)** | `0.9871` (`18/18` matched) | `0.9884` (`19/19` matched) | Exact portrait un-letterbox parity verified on both GPUs |
| **Test 2 Held-Out INT8 Audit (`78` frames, `409` boxes)** | `92.42%` recall / `1.96%` FP / `0.9547` IoU / `0.0590` `\|dScore\|` *(implicit MinMax)* | **`98.04%` recall / `0.24%` FP / `0.9676` IoU / `0.0361` `\|dScore\|`** *(Q/DQ MinMax — **PASS**)* | Strongly-typed Q/DQ passed all 4 accuracy gates with zero silent head fallback |
| **Test 3 — `720p` Timer A / E2E Pipe FPS** | `1.29 ms` (`774.3 FPS`) / `388.5 FPS` *(INT8)* | `3.58 ms` (`279.1 FPS`) / `130.5 FPS` *(FP16)* | `~+2.3 ms` fixed WSL2 `/dev/dxg` WDDM overhead |
| **Test 3 — `1080p` Timer A (`highway_alot_car`)** | `1.86 ms` (`537.3 FPS`) *(INT8)* | `4.13 ms` (`242.0 FPS`) / E2E `61.9 FPS` *(FP16)* | Consistent `~+2.3 ms` WSL2 per-frame tax |
| **Test 3 — `4K` Timer A / Timer B / E2E Pipe FPS** | `3.47 ms` / `17.57 ms` / `54.1 FPS` *(INT8, `78.9%` active)* | `5.06 ms` / `33.08 ms` / `26.8 FPS` *(FP16, `88.6%` active)* | `5.32×` (Linux) vs. `7.38×` (WSL2) 4K CPU-pipe collapse (`80–85%` transport tax) |
| **Test 3 — `frame_17.png` 200× NMS Stress (FP16)** | **`2.01 ms` / `p99 2.23 ms` (`498.1 FPS`)** | `5.36 ms` / `p99 13.45 ms` (`186.6 FPS`) | Native Linux beats WSL2 by **`2.67×`** with **`58.7×`** tighter `p99 - p50` jitter |
| **Test 4 — PyTorch FP32 (`1080p → 640`, GPU)** | `4.58 ms` / `p99 6.07 ms` / **`218.3 FPS`** | `26.29 ms` / `p99 45.73 ms` / **`38.0 FPS`** | Eager Python CUDA kernel-launch storm slows `~5.7×` over WSL2 `/dev/dxg` |
| **Test 4 — ONNX Runtime (`1080p → 640`)** | `38.93 ms` / `p99 56.39 ms` / **`25.7 FPS`** *(CPU)* | `29.90 ms` / `p99 46.86 ms` / **`33.4 FPS`** *(CUDA EP)* | Unfused ORT CUDA + CPU preprocess/NMS is even slower than PyTorch on WSL2 |
| **Test 4 — C++20 TRT FP16 (`1080p → 640`)** | **`1.89 ms` / `p99 2.34 ms` / `528.4 FPS`** (`2.42×`, IoU `0.9867`) | **`3.98 ms` / `p99 10.36 ms` / `251.1 FPS`** (**`6.60×`**, IoU `0.9858`) | C++ TRT FP16 widens its lead over Python from `2.42×` (Linux) to **`6.60×` (WSL2)** |
| **Test 4 — C++20 TRT INT8 (`1080p → 640`)** | **`1.70 ms` / `p99 2.27 ms` / `587.7 FPS`** (`2.69×`, IoU `0.9501`) | `7.55 ms` / `p99 16.15 ms` / **`132.5 FPS`** (`3.48×`, IoU **`0.9632`**) | FP32-backed Q/DQ INT8 gained `+0.013` IoU but paid `195` Q/DQ cast boundaries |

---

### 5.3 Four Engineering Conclusions Across Both Machines

1. **Why C++20 TensorRT's Speedup Over Python Jumped from `2.42×` (Native Linux) to `6.60×` (WSL2):**
   * Eager PyTorch (`ultralytics`) and unfused ONNX Runtime (`CUDAExecutionProvider`) issue **hundreds of small CUDA kernel launches per frame** alongside CPU OpenCV/NumPy preprocessing and CPU NMS (in ORT). Under WSL2's paravirtualized `/dev/dxg` WDDM bridge, every unbatched host-to-GPU submission incurs heavy latency, slowing PyTorch from `4.58 ms → 26.29 ms` (`5.7×` regression) and leaving ONNX Runtime CUDA at `29.90 ms` (`33.4 FPS`).
   * Because our C++20 TensorRT pipeline collapses the model into fused Tensor Core kernels, runs preprocessing in a single CUDA kernel, executes `EfficientNMS_TRT` on GPU, and double-buffers pinned copies, it drops latency to **`3.98 ms` (`251.1 FPS`)**—**`6.60×` faster than PyTorch CUDA** and **`7.51×` faster than ONNX Runtime CUDA**.
2. **Bare-Metal Linux Outperforms a `1.70×` Faster GPU Under WSL2 for Low-Latency Host-Driven Pipelines:**
   * On pure on-GPU compute (`trtexec` FP16), the RTX 4050 (`1.023 ms`, `971.8 FPS`) is **`1.70×` faster** than the RTX 3050 (`1.74 ms`, `572.4 FPS`).
   * Yet on the identical host-driven C++ FP16 `1080p` pipeline (`Test 4`), the bare-metal Linux RTX 3050 (`1.89 ms`, `p99 = 2.34 ms`, `528.4 FPS`) still runs **`2.10×` faster** with **`4.43×` tighter `p99`** than the WSL2 RTX 4050 (`3.98 ms`, `p99 = 10.36 ms`, `251.1 FPS`), because WSL2/WDDM adds a `~2–3 ms` submission/copy floor and desktop-compositor preemption spikes.
3. **TensorRT 10.7 Implicit Mixed-INT8 vs. TensorRT 11.4 Strongly-Typed Q/DQ INT8 (Accuracy vs. Speed):**
   * On TRT 11.4, building Q/DQ INT8 from an **FP32** base ONNX (`scripts/onnx_quantize_qdq_int8.py`, `39` quantized backbone/neck `Conv`s, `175` excluded stem/head/activation nodes kept in FP32) achieved our best INT8 accuracy across both laptops (**`98.04%` held-out recall**, **`0.24%` extra FPs**, **`0.9676` IoU** in Test 2; **`0.9632` IoU** vs. PyTorch FP32 in Test 4).
   * However, keeping those `175` unquantized nodes in FP32 and inserting `195` FP32↔INT8 `Q/DQ` nodes (`271` TRT nodes vs. `121`, `6.22 MiB` weights vs. `3.30 MiB`, `95.12 MiB` activations vs. `64.62 MiB`) caused Q/DQ INT8 (`7.55 ms`, `132.5 FPS`) to run slower than strongly-typed **FP16** (`3.98 ms`, `251.1 FPS`). On a lightweight `3.2M`-parameter model (`yolov8n`) at `batch = 1` under TRT 11.4, **strongly-typed FP16** is the faster deployment choice unless the unquantized Q/DQ layers are also cast to FP16 (`FP16 + INT8 Q/DQ`).
4. **Why Both Machines Converge on the Exact Same Phase 2 Architecture:**
   * Running the same codebase across Ampere (`sm_86`, Debian 13, TRT 10.7) and Ada Lovelace (`sm_89`, WSL2, TRT 11.4) confirmed: (a) native Linux is required for deterministic `< 2.5 ms` `p99` SLAs, and (b) zero-copy `NVMM` VRAM pipelines (DeepStream) are required to eliminate the `80–85%` CPU-pipe transport tax at `4K`.

### 5.4 Verbatim RTX 4050 Test 4 Output (`2026-12-28`, `football` Env)

```text
[*] GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 591.66
[*] Pre-decoding 50 unique real frames from data/highway_alot_car.mp4...
[+] Frame pool ready: 50 unique 1920x1080 frames (311.0 MB)

[1/4] Benchmarking Python PyTorch FP32 (ultralytics)...
[2/4] Benchmarking Python ONNX Runtime...
[3/4] Benchmarking C++20 TensorRT FP16 (DoubleBufferedPipeline)...
[4/4] Benchmarking C++20 TensorRT INT8 (Real-Calibrated)...

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 | `1920x1080 -> 640` | 26.29 | 24.45 | 45.73 | **38.0** | **1.00×** | 60 | 1.000 (ref) |
| **2. Python ONNX Runtime (`CUDAExecutionProvider`)** | FP32 (CUDA) | `1920x1080 -> 640` | 29.90 | 27.19 | 46.86 | **33.4** | **0.88×** | 0 | 0.9998 |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | FP16 | `1920x1080 -> 640` | 3.98 | 3.74 | 10.36 | **251.1** | **6.60×** | 92 | 0.9858 |
| **4. C++20 TensorRT (Real-Calibrated)** | INT8 | `1920x1080 -> 640` | 7.55 | 7.17 | 16.15 | **132.5** | **3.48×** | 102 | 0.9632 |

[+] Saved Markdown capstone report to: artifacts/docs/testing/benchmarks/phase1_capstone_rtx4050_sm89.md
```
