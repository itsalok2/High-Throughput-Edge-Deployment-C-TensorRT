# High-Throughput Edge Deployment & C++20 TensorRT Zero-Copy Inference Engine

<div align="center">

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.4%20%2F%2012.8-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.7%20%7C%2011.4%2B-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Status](https://img.shields.io/badge/Phase%201-Verified%20End--to--End-10B981?style=for-the-badge)
![GPU](https://img.shields.io/badge/Benchmarked-RTX%203050%206GB%20(sm__86)-1F2937?style=for-the-badge&logo=nvidia&logoColor=76B900)

**Pure C++20 / CUDA / TensorRT real-time object detection engine with ONNX Graph Surgery (`EfficientNMS_TRT`), fused sub-millisecond CUDA preprocessing, real-data INT8 MinMax mixed-precision calibration, and ping-pong double-buffered async streaming.**

[Capstone Benchmark](#-capstone-4-way-benchmark-real-1080p-traffic) • [Architecture](#-system-architecture) • [Validation Suite (Tests 1–4)](#-phase-1-validation--forensics-suite) • [4K120 NVDEC Study](#-4k--120-fps-hardware-decode-benchmark) • [Quick Start](#-quick-start-build--reproduce) • [Docs Index](#-documentation--forensics-index)

</div>

---

## Key Measured Results — RTX 3050 6GB Laptop (`sm_86`, Native Debian 13)

| Headline Metric | Measured Result | Engineering Context |
| :--- | :--- | :--- |
| **1080p → 640 Real-Video Throughput (INT8)** | **`587.7 FPS`** (`1.70 ms` avg / `2.27 ms` p99) | **`2.69×`** faster than PyTorch GPU, **`22.9×`** faster than ONNX Runtime CPU on 500 real highway frames *(up to `598.6 FPS` across runs)* |
| **1080p → 640 Real-Video Throughput (FP16)** | **`528.4 FPS`** (`1.89 ms` avg / `2.34 ms` p99) | **`2.42×`** faster than PyTorch GPU with **`0.9867` Mean Box IoU** vs. FP32 (`0.01 ms` cross-day variance) |
| **720p Real-Video Core Engine (INT8)** | **`774.3 FPS`** (`1.29 ms` avg / `2.21 ms` p99) | Active multi-vehicle NMS (`8.05` boxes/frame) across 500 live-decoded frames |
| **4K Real-Video Core Engine (INT8)** | **`288.0 FPS`** (`3.47 ms` avg) | `3840×2160` (`24.88 MB/frame`) PCIe DMA + fused CUDA letterbox + INT8 TRT + NMS |
| **Accuracy Retention (Real-Calibrated)** | **`0.9867` IoU** (FP16) / **`0.9501` IoU** (INT8) | Verified on unseen real frames across `720p`, `1080p`, `1440p`, `4K`, and `Portrait 608×1080` |
| **4K @ 120 FPS NVDEC H.265 Decode** | **`442 FPS`** (`2.26 ms` / `3.68×` real-time) | **`0.09` CPU cores** (`144×` less CPU time than FFmpeg CPU decode), `0 ms` PCIe transfer |
| **Engine Plan & Runtime Footprint** | **`6.9 MiB`** (INT8) / **`9.4 MiB`** (FP16) | `~67–83 MiB` TensorRT context VRAM (`~194–206 MiB` total process VRAM, `< 3.4%` of 6 GB) |

---

## Capstone 4-Way Benchmark (Real 1080p Traffic)

All 4 runtimes evaluated in **isolated child processes** over the **exact same 500 real `1920×1080` frames** (`50` unique pre-decoded frames from `data/highway_alot_car.mp4`, ~11–30 active vehicles/frame, `20` warmup frames, `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`).

> Full Test 4 forensics & cross-day variance report: [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) • Archived scoreboard: [phase1_capstone_rtx3050_sm86.md](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md)

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 (GPU) | `1920×1080 → 640` | `4.58` | `4.49` | `6.07` | **218.3** | **1.00×** | `170`* | `1.0000` (ref) |
| **2. Python ONNX Runtime** | FP32 (CPU) | `1920×1080 → 640` | `38.93` | `38.00` | `56.39` | **25.7** | **0.12×** | `0` | `0.9997` |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | **FP16** | `1920×1080 → 640` | **`1.89`** | **`1.85`** | **`2.34`** | **528.4** | **2.42×** | `206` | **`0.9867`** |
| **4. C++20 TensorRT (Real-Calibrated)** | **INT8** | `1920×1080 → 640` | **`1.70`** | **`1.63`** | **`2.27`** | **587.7** | **2.69×** | **`194`** | **`0.9501`** |

*\*Notes: PyTorch's `170 MiB` reflects `torch.cuda.max_memory_reserved()` (allocator only, excluding ~300+ MiB CUDA runtime context); C++ TensorRT's `194–206 MiB` reflects full `nvidia-smi` process GPU memory (CUDA context + engine + double-buffered 1080p slots). ONNX Runtime ran on `CPUExecutionProvider` (no `onnxruntime-gpu` installed in test env).*

---

## System Architecture

```mermaid
flowchart LR
    subgraph HOST["Host Pinned RAM (cudaMallocHost)"]
        F["Raw BGR24 Frame (W × H × 3)<br/>6.22 MB @ 1080p"]
    end

    subgraph S0["Ping-Pong Slot 0 / Slot 1 (Non-Blocking CUDA Streams)"]
        DMA["cudaMemcpyAsync<br/>Single-Copy PCIe DMA"]
        PRE["Fused CUDA Kernel (cuda_preprocess.cu)<br/>Pixel-Center Bilinear + Gray-114 Letterbox<br/>+ BGR→RGB + /255 + HWC→CHW (~0.25 ms)"]
        EVT["cudaEvent_t Guard<br/>(Zero-Extra-VRAM Context Serialization)"]
        TRT["TensorRT FP16 / Mixed-INT8<br/>+ Grafted EfficientNMS_TRT (<0.2 ms)"]
        D2H["cudaMemcpyAsync D2H<br/>~7.2 KB (~390× smaller than 2.82 MB raw!)"]
    end

    subgraph POST["Host Post-Process (<0.05 ms)"]
        UNL["Inverse-Affine Un-Letterbox + Clamp<br/>Final W × H Pixel Boxes"]
    end

    F --> DMA --> PRE --> EVT --> TRT --> D2H --> UNL
```

### Why This Pipeline Outperforms Naive Deployments
1. **Page-Locked Pinned RAM (`HostPinnedBuffer<T>` / `CudaPinnedAllocator<T>`):** Eliminates hidden OS staging copies for direct single-hop PCIe DMA transfers.
2. **Fused 2D CUDA Preprocessing (`src/preprocess/cuda_preprocess.cu`):** Replaces CPU `cv::resize` + `cv::cvtColor` + `cv::dnn::blobFromImage` (~15–25 ms) with a single pixel-center-aligned CUDA kernel (`~0.25 ms`).
3. **ONNX Graph Surgery + `EfficientNMS_TRT` (`scripts/onnx_surgery_*.py`):** Transposes `[B, 84, 8400] → [B, 8400, 84]`, converts `cxcywh → xyxy`, and runs GPU NMS inside TensorRT—shrinking GPU→CPU readback by **`~390×`** (`2.82 MB → ~7.2 KB`).
4. **Race-Free Ping-Pong Double Buffering (`include/pipeline/double_buffered_pipeline.hpp`):** Overlaps Frame $t+1$'s PCIe H2D copy + CUDA preprocessing on Stream 1 with Frame $t$'s TensorRT execution on Stream 0, using a lightweight `cudaEvent_t` barrier to serialize the shared `IExecutionContext` with zero duplicate VRAM.

---

## Phase 1 Validation & Forensics Suite

Rather than trusting synthetic zero-box benchmarks alone, the engine was verified end-to-end across **4 real-task validation tests** (documented in full under [artifacts/docs/testing/](./artifacts/docs/testing/)).

### Test 1 — Single-Image Numerical & Visual Parity (`PyTorch FP32` vs. `C++ TRT FP16`)
> Full report: [phase1_test_01_finding.md](./artifacts/docs/testing/phase1_test_01_finding.md)

Testing across 5 resolutions (including a `608×1080` **portrait crop** to exercise left/right `ox > 0` letterbox bars) uncovered a subtle **corner-aligned vs. pixel-center bilinear sampling offset** in `cuda_preprocess.cu`. Applying the pixel-center fix (`(dst + 0.5) * inv_scale - 0.5`) improved IoU by up to **`+0.100`** and tightened confidence parity by **`35×–43×`**:

| Test Image | Resolution | Aspect / Padding | Before Fix IoU | **After Fix Mean IoU** | **Max `\|dScore\|`** | Missed / Extra | Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :---: |
| `01_highway_some_720p.jpg` | `1280×720` | Landscape (`oy > 0`) | `0.9139` | **`0.9857`** | **`0.0050`** | `0 / 0` | **PASS** |
| `02_highway_alot_1080p.jpg` | `1920×1080` | Landscape (`oy > 0`) | `0.8856` | **`0.9857`** | **`0.0032`** | `0 / 0` | **PASS** |
| `03_highway_4k.jpg` | `3840×2160` | Landscape (`oy > 0`) | *(missed)* | **`0.9764`** | **`0.0056`** | `0 / 0` | **PASS** |
| `04_bird_1440p.jpg` | `2560×1440` | Landscape (`oy > 0`) | `0.9112` | **`0.9949`** | **`0.0007`** | `0 / 0` | **PASS** |
| `05_highway_portrait.jpg` | `608×1080` | Portrait (`ox > 0`) | `0.9626` | **`0.9871`** | `0.0320`* | `0 / 0` | **PASS*** |

*\*`18/18` boxes matched (`min IoU = 0.9747`); tiny `0.15 px` fractional padding delta (`ox = 139.85` vs. OpenCV integer `140`).*

---

### Test 2 — Real-Data INT8 Calibration & Quantization Forensics (`232` Calib / `78` Unseen Val Frames)
> Full report: [phase1_test_02_finding.md](./artifacts/docs/testing/phase1_test_02_finding.md)

Calibrating on `232` temporally split `.cbgr` frames (`75%` calib / `25%` unseen validation) through the exact runtime CUDA kernel initially exposed a **0% recall collapse** under naive `IInt8EntropyCalibrator2`. Decoding IEEE-754 hex scales inside `artifacts/calibration.cache` proved the exact cause:
1. **`43.75%` gray-114 letterbox bars** tricked KL-divergence into clipping `images` at **`0.4500`** (crushing bright pixels).
2. **`99.99%` background anchor cells** tricked KL-divergence into clipping `/model.22/Sigmoid_output_0` at **`0.2780`** (just above the `0.25` NMS cutoff), while asymmetric SiLU activations inside `model.1–21` were over-clipped.

Switching to **`IInt8MinMaxCalibrator`** + mixed-precision pinning of the stem (`/model.0–2/`) and detection head (`/model.22/` + NMS) solved the collapse completely:

| Experimental Stage | Quantization Strategy | Held-Out Recall (`>=0.30`) | Extra FP Rate | Mean Matched IoU | Mean `\|dScore\|` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Stage 1 (Baseline)** | Pure INT8 (`EntropyCalibrator2`) | `0.00%` (`0/409`) | `0.00%` | `N/A` | `N/A` |
| **Stage 2** | Mixed-Precision Stem/Head + `EntropyCalibrator2` | `17.36%` (`71/409`) | `0.24%` | `0.9400` | `0.3082` |
| **Stage 3** | Mixed-Precision + `IInt8MinMaxCalibrator` | `88.51%` (`362/409`) | `2.44%` | **`0.9592`** | `0.0629` |
| **Stage 4 (Final)** | Full `/model.0–2/` & `/model.22/` Pinning + `MinMaxCalibrator` | **`92.42%` (`378/409`)** | **`1.96%`** | **`0.9547`** | **`0.0590`** |

*(On the 500-frame `1080p` capstone benchmark, this real-calibrated INT8 engine achieved **`587.7–598.6 FPS` (`1.67–1.70 ms`)** with **`0.9501` Mean IoU vs. PyTorch FP32**.)*

---

### Test 3 — End-to-End Real Video Pipeline (`NVDEC → C++ Engine → Annotated MP4`) & Active-NMS Stress
> Full report: [phase1_test_03_finding.md](./artifacts/docs/testing/phase1_test_03_finding.md)

Validated live `ffmpeg` `h264_cuvid` pipe ingestion across **4 resolutions (`720p`, `1080p`, `1440p`, `4K`)**, a **1-frame boundary edge case**, and a **200-frame dense-crowd NMS stress test (`frame_17.png`)**—passing all 5 automated JSONL assertions (`frame` alignment, finite clamped coordinates, valid COCO classes/scores, active ratio, and temporal continuity):

| Real Video / Stress Input | Resolution (`BGR24`) | Engine | Frames | Timer A: Core Engine (`Avg / p99`) | **Timer A FPS** | True E2E Pipe FPS | Pipe Tax | Boxes / Frame | Status |
| :--- | :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| `highway_some_car.mp4` | `1280×720` (`2.76 MB`) | INT8 | `500` | `1.29 / 2.21 ms` | **`774.3 FPS`** | `388.5 FPS` | `1.99×` | `8.05` | **PASS** |
| `highway_alot_car.mp4` | `1920×1080` (`6.22 MB`) | INT8 | `233` | `1.86 / 2.99 ms` | **`537.3 FPS`** | *(full render)* | — | `11.37` | **PASS** |
| `bird.mp4` | `2560×1440` (`11.06 MB`) | INT8 | `300` | `2.83 / 4.92 ms` | **`353.3 FPS`** | `120.6 FPS` | `2.93×` | `1.05` | **PASS** |
| `highway_car.mp4` | `3840×2160` (`24.88 MB`) | INT8 | `360` | `3.47 / 7.55 ms` | **`288.0 FPS`** | `54.1 FPS` | **`5.32×`** | `1.20` | **PASS** |
| `frame_17.png` *(200× crowd)* | `2320×1080` (`7.52 MB`) | FP16 | `200` | `2.01 / 2.23 ms` | **`498.1 FPS`** | *(in-memory)* | — | `14` | **PASS** |
| `highway_alot_car.mp4` *(1f)* | `1920×1080` (`6.22 MB`) | FP16 | `1` | `0.76 ms` *(flush tail)* | — | — | — | `13` | **PASS** |

> **Key Architectural Proof for Phase 2:** At `4K`, bouncing `24.88 MB/frame` out of NVDEC → CPU `64 KB` OS pipe → back over PCIe adds **`~14.1 ms/frame`** (`288 FPS → 54.1 FPS`, a `5.32×` penalty). Phase 2 eliminates this completely via **NVIDIA DeepStream zero-copy `NVMM` VRAM pipelines**.

---

### Test 4 — Capstone 4-Way Real-Video Benchmark & Cross-Day Stability (`500` Pre-Decoded `1080p` Frames)
> Full report: [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) • Archived baseline: [phase1_capstone_rtx3050_sm86.md](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md)

Executed all 4 runtimes in isolated child processes over the exact same `50` pre-decoded `1920×1080` highway frames (`311.0 MB` RAM pool, `20` warmup + `500` timed frames) across two separate days (`Dec 27` & `Dec 28`) to verify determinism, tail-latency stability (`p99`), and accuracy retention:

| Runtime Stack | Run 1 (`Dec 27`: Avg / p99 / FPS) | Run 2 (`Dec 28`: Avg / p99 / FPS) | Cross-Day Drift | Tail Spread (`p99 - p50`) | Mean IoU vs. FP32 | Status |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: |
| **Python PyTorch FP32 (GPU)** | `4.48 / 5.14 ms` (`223.4 FPS`) | `4.58 / 6.07 ms` (`218.3 FPS`) | `+0.93 ms` p99 spike | `1.58 ms` | `1.0000` | Baseline |
| **Python ONNX Runtime (CPU)** | `34.28 / 85.17 ms` (`29.2 FPS`) | `38.93 / 56.39 ms` (`25.7 FPS`) | `-28.8 ms` p99 swing | `18.39 ms` | `0.9997` | Baseline |
| **C++20 TRT FP16** | `1.89 / 2.35 ms` (`529.2 FPS`) | **`1.89 / 2.34 ms` (`528.4 FPS`)** | **`0.01 ms` (`0.15%`)** | **`0.49 ms`** | **`0.9867`** | **PASS** |
| **C++20 TRT INT8 (Real-Calib)** | `1.67 / 2.17 ms` (`598.6 FPS`) | **`1.70 / 2.27 ms` (`587.7 FPS`)** | `+0.03 ms` (`1.8%`) | **`0.64 ms`** | **`0.9501`** | **PASS** |

* **Key Takeaways:** C++20 TensorRT cuts `p99` tail latency by **`2.67×`** vs. PyTorch (`6.07 ms → 2.27 ms`) with zero Python GC stalls (`0.01 ms` cross-day FP16 variance) and bit-identical IoU across runs (`0.9867` FP16 / `0.9501` INT8), consuming only **`20.4%`** of a `120 FPS` (`8.33 ms`) frame budget.

---

## 4K @ 120 FPS Hardware Decode Benchmark

Measured across `500` real 4K frames (`3840×2160`, `120 FPS`, `8.33 ms` real-time budget) on the same RTX 3050 6GB (`1× Ampere NVDEC`):

> Full forensics: [phase1_benchmark_and_systems_deep_dive.md](./artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md)

| Decode Method | Measured FPS | ms / Frame | vs. 120 FPS | Active CPU Cores | Peak RAM | Decoded Frame Location |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **OpenCV CPU (`cv2.VideoCapture` H.264)** | `120.4 FPS` | `8.30 ms` | `1.00×` *(starved)* | `~6–8 cores` | High | CPU RAM (needs PCIe copy) |
| **FFmpeg Software CPU (H.264 YUV)** | `307.0 FPS` | `3.26 ms` | `2.56×` | `8.76 cores` @ 100% | `484 MB` | CPU RAM (needs BGR + PCIe) |
| **NVIDIA NVDEC H.264 (`h264_cuvid`)** | `198.0 FPS` | `5.05 ms` | `1.65×` | **`0.03 cores`** | `228 MB` | **GPU VRAM (0 ms PCIe)** |
| **NVIDIA NVDEC H.265 (`hevc_cuvid`)** | **`442.0 FPS`** | **`2.26 ms`** | **`3.68×`** | **`0.09 cores`** | **`228 MB`** | **GPU VRAM (0 ms PCIe)** |

*(Diagnostic `-surfaces 16 -resize 640x360` confirmed `198 FPS` H.264 is CABAC silicon-clock bound, while switching the bitstream to H.265 unlocks a **`2.23×`** speedup on the exact same GPU—and `519.2 FPS` on RTX 4050 `sm_89`.)*

---

## Key Systems & Portability Lessons Solved

* **Double-Buffer Concurrency Fixes:** Fixed an accidental sequential slot-index stall and eliminated a shared `nvinfer1::IExecutionContext` data race across CUDA streams using `cudaEvent_t` (`cudaEventDisableTiming`) with zero extra activation VRAM.
* **Cross-GPU / TensorRT 10 ↔ 11 Portability:** Single codebase builds cleanly on both **RTX 3050 (`sm_86`, Debian 13, GCC 13, TRT 10.7)** and **RTX 4050 (`sm_89`, WSL2 Ubuntu, CUDA 12.8, TRT 11.4+)** via `CMakePresets.json`, `./scripts/build.sh`, `#if NV_TENSORRT_MAJOR < 11` guards, and `scripts/onnx_convert_fp16.py`.
* **Monotonic Timing & NVTX Profiling:** Replaced `high_resolution_clock` (which jumped backwards during WSL2 host clock sync) with `std::chrono::steady_clock` and instrumented `Pipe_Read_BGR` / `TRT_Submit_Collect` with `nvtx3` ranges for Nsight Systems (`nsys`).

---

## Repository Structure

```text
.
├── CMakeLists.txt & CMakePresets.json       # Auto-detects sm_86/sm_89, CUDA & TRT 10/11
├── include/
│   ├── common/error_handling.hpp            # CUDA_CHECK macros
│   ├── memory/                              # DeviceBuffer, HostPinnedBuffer, CudaPinnedAllocator, UnifiedZeroCopyBuffer
│   ├── preprocess/cuda_preprocess.cuh       # Inverse-affine letterbox & NormParams
│   ├── engine/                              # TensorRTEngine, TrtLogger, Int8MinMax/EntropyCalibrator
│   └── pipeline/double_buffered_pipeline.hpp# Ping-pong async CUDA streams + un-letterbox
├── src/
│   ├── preprocess/cuda_preprocess.cu        # Fused pixel-center bilinear + BGR→RGB + norm kernel
│   ├── engine/trt_engine.cpp                # Dynamic profiles, mixed-precision INT8 & engine serialization
│   └── main.cpp                             # CLI: --build, --image-bgr, --video, --bench-real-bgr, benchmark
├── scripts/
│   ├── build.sh                             # Portable one-command CMake preset builder
│   ├── export_yolo_onnx.py                  # Dynamic-batch YOLOv8 ONNX export
│   ├── onnx_surgery_*.py & onnx_convert_fp16.py # Graph surgery, EfficientNMS_TRT grafting & TRT11 FP16
│   ├── prepare_calib_set.py                 # 75%/25% temporal split (.cbgr calib + unseen .jpg val)
│   └── phase1_tests/                        # 01_verify_parity.py, 02_audit_int8_accuracy.py,
│                                            # 03_run_video_pipeline.py, 04_capstone_benchmark.py
└── artifacts/docs/                          # Complete findings, playbooks, benchmarks & Phase 2 roadmap
```

---

## Quick Start: Build & Reproduce

### 1. Export & Graft ONNX (`EfficientNMS_TRT`)
```bash
conda activate football
mkdir -p artifacts/onnx_files
python3 scripts/export_yolo_onnx.py --model yolov8n.pt --output artifacts/onnx_files/yolov8n_raw.onnx --imgsz 640 --dynamic
python3 scripts/onnx_surgery_step1_slice.py
python3 scripts/onnx_surgery_step2_coords.py
python3 scripts/onnx_surgery_efficient_nms.py
```

### 2. Compile C++20 / CUDA Engine Runner
```bash
./scripts/build.sh
```

### 3. Build Engines (FP16 & Real-Calibrated INT8)
```bash
# FP16 engine (TRT 10)
./build/tensorrt_engine_runner --build \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_efficient_nms.engine

# Real-data INT8 engine (generate .cbgr set first, then calibrate)
python3 scripts/prepare_calib_set.py
./build/tensorrt_engine_runner --build --int8 \
  --calib-dir data/test_suite/calib_bgr \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_int8.engine
```

### 4. Run Full Real-Task Validation Suite (Tests 1 → 4)
```bash
# Test 1: Numerical & visual parity (PyTorch FP32 vs. C++ TRT FP16)
python3 scripts/phase1_tests/01_verify_parity.py --images data/test_suite/images

# Test 2: Held-out INT8 vs. FP16 accuracy audit
python3 scripts/phase1_tests/02_audit_int8_accuracy.py

# Test 3: End-to-end real video pipeline (NVDEC pipe + 5 assertions + H.264 annotated MP4)
python3 scripts/phase1_tests/03_run_video_pipeline.py \
  --video data/highway_alot_car.mp4 \
  --engine artifacts/yolov8n_int8.engine

# Test 4: 500-frame 4-way capstone benchmark (PyTorch vs. ORT vs. C++ FP16 vs. C++ INT8)
python3 scripts/phase1_tests/04_capstone_benchmark.py \
  --video data/highway_alot_car.mp4 \
  --report-md artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md
```

---

## Documentation & Forensics Index

| Document | Contents |
| :--- | :--- |
| [phase1_benchmark_and_systems_deep_dive.md](./artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md) | Full systems analysis: concurrency bug fixes, GCC linker forensics, 4K120 NVDEC H.264 vs. H.265, RTX 3050 vs. 4050 WDDM study |
| [phase1_benchmark_commands_playbook.md](./artifacts/docs/phase_completion/phase1_benchmark_commands_playbook.md) | Reproducible command playbook for fresh machines (`sm_86` / `sm_89`) |
| [phase1_real_task_testing_and_calibration_guide.md](./artifacts/docs/testing/phase1_real_task_testing_and_calibration_guide.md) | Complete 4-pillar real-task validation & dataset selection specification |
| [phase1_test_01_finding.md](./artifacts/docs/testing/phase1_test_01_finding.md) | Test 1 parity results & pixel-center bilinear alignment fix (`+0.10` IoU) |
| [phase1_test_02_finding.md](./artifacts/docs/testing/phase1_test_02_finding.md) | Test 2 `calibration.cache` IEEE-754 forensics & `Entropy` → `MinMax` mixed-precision progression |
| [phase1_test_03_finding.md](./artifacts/docs/testing/phase1_test_03_finding.md) | Test 3 multi-resolution real-video scaling (`720p` → `4K`), crowd stress & pipe bottleneck proof |
| [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) | Test 4 capstone 4-way benchmark forensics, cross-day `p99` stability, Amdahl & VRAM breakdown |
| [phase1_capstone_rtx3050_sm86.md](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md) | Archived Test 4 RTX 3050 4-way capstone scoreboard |
| [rtx4050_antigravity_handoff.md](./artifacts/docs/testing/rtx4050_antigravity_handoff.md) | Turnkey RTX 4050 (`sm_89`, TRT 11.4+) cross-laptop testing handoff |

---

## Roadmap

- [x] **Phase 1 (Weeks 1–4): High-Throughput Edge Deployment & C++20 TensorRT Engine** — Complete & verified end-to-end (`587.7–598.6 FPS` INT8 / `528.4–529.2 FPS` FP16 on `1080p`).
- [ ] **Phase 2 (Weeks 5–8): Multi-Camera MOT, Cross-Camera Re-ID & Video Analytics** — DeepStream `NVMM` zero-copy RTSP multiplexing (`batch=4..10`), C++20 `Eigen` 8-D Kalman Filter + `lapjv` BoT-SORT, OSNet Re-ID + FAISS global IDs, zone/dwell/KDE heatmaps ([DETAILED_LEARNING_PLAN_PHASE2.md](./artifacts/docs/phasewise_learning_docs/DETAILED_LEARNING_PLAN_PHASE2.md)).
