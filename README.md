# High-Throughput Edge Deployment & C++20 TensorRT Zero-Copy Inference Engine

<div align="center">

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?style=for-the-badge&logo=cplusplus&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.5-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-10.7%20%7C%2011.4-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Status](https://img.shields.io/badge/Phase%201-Verified%20End--to--End-10B981?style=for-the-badge)
![GPU](https://img.shields.io/badge/Benchmarked-RTX%203050%20(sm__86)%20%7C%20RTX%204050%20(sm__89)-1F2937?style=for-the-badge&logo=nvidia&logoColor=76B900)

**C++20 / CUDA / TensorRT real-time object detection engine with ONNX Graph Surgery (`EfficientNMS_TRT`), fused sub-millisecond CUDA preprocessing, real-data INT8 MinMax calibration (`TRT 10` implicit + `TRT 11` strongly-typed Q/DQ), and ping-pong double-buffered async streaming.**

[Capstone Benchmark](#capstone-4-way-benchmark-real-1080p-traffic) • [Cross-GPU Analysis](#cross-gpu--systems-analysis-rtx-3050-linux-vs-rtx-4050-wsl2) • [Architecture](#system-architecture) • [Validation Suite](#phase-1-validation-summary-tests-14--nvdec) • [Quick Start](#quick-start-build--reproduce) • [Docs Index](#documentation--forensics-index)

</div>

---

## Capstone 4-Way Benchmark (Real 1080p Traffic)

All 4 runtimes ran in **isolated child processes** over the exact same **500 real `1920×1080` frames** (`50` unique pre-decoded frames from `data/highway_alot_car.mp4`, `20` warmup frames, `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`) on an **RTX 3050 6GB Laptop (`sm_86`, Native Debian 13, CUDA 12.4, TensorRT 10.7)**.

![Phase 1 Capstone Benchmark](./artifacts/docs/assets/phase1_capstone_benchmark.png)

| Runtime Stack | Precision | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 (GPU) | `4.58` | `4.49` | `6.07` | **218.3** | **1.00×** | `170`* | `1.0000` (ref) |
| **2. Python ONNX Runtime** | FP32 (CPU) | `38.93` | `38.00` | `56.39` | **25.7** | **0.12×** | `0` | `0.9997` |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | **FP16** | **`1.89`** | **`1.85`** | **`2.34`** | **528.4** | **2.42×** | `206` | **`0.9867`** |
| **4. C++20 TensorRT (Real-Calibrated)** | **INT8** | **`1.70`** | **`1.63`** | **`2.27`** | **587.7** | **2.69×** | **`194`** | **`0.9501`** |

*\*PyTorch's `170 MiB` reflects `torch.cuda.max_memory_reserved()` (allocator only, excluding ~300+ MiB CUDA runtime context); TensorRT's `194–206 MiB` is full `nvidia-smi` process VRAM (`~67–83 MiB` engine context + CUDA context + double-buffered 1080p slots). Full cross-day variance (`0.01 ms` FP16 drift) & archived scoreboards: [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) • [rtx3050_sm86](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md) • [rtx4050_sm89](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx4050_sm89.md).*

---

## Cross-GPU & Systems Analysis (`RTX 3050 Linux` vs. `RTX 4050 WSL2`)

Running the same codebase across **RTX 3050 (`sm_86`, Native Debian 13, TRT 10.7)** and **RTX 4050 (`sm_89`, WSL2 Ubuntu 22.04, CUDA 13.5, TRT 11.4.0)** exposed two major systems bottlenecks that raw GPU specs hide:

![Cross-GPU and CPU-Pipe Bottleneck Analysis](./artifacts/docs/assets/phase1_cross_gpu_and_pipe_tax.png)

| Metric | RTX 3050 (`sm_86`, Native Linux, TRT 10.7) | RTX 4050 (`sm_89`, WSL2/WDDM, TRT 11.4) |
| :--- | :--- | :--- |
| **`trtexec` FP16 (Pure GPU Compute)** | `1.74 ms` (`572.4 FPS`) | **`1.023 ms` (`971.8 FPS`)** *(1.70× faster silicon)* |
| **Test 2 Held-Out INT8 Audit (`78`f / `409` boxes)** | `92.42%` recall / `1.96%` FP / `0.9547` IoU | **`98.04%` recall / `0.24%` FP / `0.9676` IoU** *(Q/DQ — PASS)* |
| **Test 3 `frame_17.png` 200× FP16 Stress** | **`2.01 ms` (`498.1 FPS`), `p99 2.23 ms`** | `5.36 ms` (`186.6 FPS`), `p99 13.45 ms` |
| **Test 3 `4K` Core Engine / True E2E Pipe** | `288.0 FPS` / `54.1 FPS` *(INT8, `5.3×` drop)* | `197.8 FPS` / `26.8 FPS` *(FP16, `7.4×` drop)* |
| **Test 4 PyTorch FP32 / ORT (`1080p → 640`)** | `4.58 ms` (`218.3 FPS`) / `38.93 ms` *(CPU)* | `26.29 ms` (`38.0 FPS`) / `29.90 ms` *(CUDA EP)* |
| **Test 4 C++20 TRT FP16 (`1080p → 640`)** | **`1.89 ms` (`528.4 FPS`)**, `2.42×`, IoU `0.9867` | **`3.98 ms` (`251.1 FPS`)**, **`6.60×`**, IoU `0.9858` |
| **Test 4 C++20 TRT INT8 (`1080p → 640`)** | **`1.70 ms` (`587.7 FPS`)**, `2.69×`, IoU `0.9501` | `7.55 ms` (`132.5 FPS`), `3.48×`, IoU **`0.9632`** |

### Explaining the Non-Obvious Numbers
* **Why is the faster RTX 4050 slower than the RTX 3050 on end-to-end tests?** On pure on-GPU compute (`trtexec`), RTX 4050 silicon is **`1.70×` faster** (`1.02 ms` vs. `1.74 ms`). In host-driven per-frame pipelines, however, WSL2 routes every `cudaMemcpyAsync`, kernel launch, and event sync through Hyper-V `/dev/dxg` into Windows' **WDDM** scheduler, adding a **`+2–3 ms/frame` floor** and desktop-compositor preemption spikes (`p99` `13.45 ms` vs. `2.23 ms` on bare-metal Debian). Unfused Python frameworks suffer even worse (`PyTorch`: `4.58 → 26.29 ms`, `5.7×` slower), widening C++ TensorRT's speedup on WSL2 to **`6.60×`** over PyTorch and **`7.51×`** over ONNX Runtime CUDA.
* **Why is TRT 11 Q/DQ INT8 (`7.55 ms`) slower than FP16 (`3.98 ms`) on RTX 4050?** To guarantee accuracy on TensorRT 11.4+ (strongly typed only), `scripts/onnx_quantize_qdq_int8.py` quantized `39` backbone/neck `Conv` nodes to symmetric `QInt8` while excluding `175` sensitive stem/head/activation nodes from the **FP32** base ONNX. That strict isolation achieved **`98.04%` held-out recall (`0.9676` IoU)**—beating TRT 10.7's advisory pinning (`92.42%`)—but left those `175` nodes in FP32 with `195` FP32↔INT8 `Q/DQ` cast boundaries (`271` TRT nodes vs. `121`). At `batch = 1` on `yolov8n`, strongly-typed **FP16** is therefore faster unless unquantized nodes are also cast to FP16.
* **Why does a `288 FPS` 4K engine collapse to `54 FPS` (`26.8 FPS` on WSL2) end-to-end?** Each 4K `BGR24` frame is **`24.88 MB`**. Downloading decoded frames from NVDEC → CPU `NV12→BGR24` → `64 KB` OS pipe (`~388` chunks/frame) → re-uploading `24.88 MB` back into VRAM consumes **`80–85%` of total frame time** (`14.1 ms` on Linux, `28.0 ms` on WSL2). Phase 2 eliminates this detour via **DeepStream zero-copy `NVMM` VRAM buffers**.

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

1. **Page-Locked Pinned RAM (`HostPinnedBuffer<T>` / `CudaPinnedAllocator<T>`):** Direct single-hop PCIe DMA transfers without hidden OS staging copies.
2. **Fused 2D CUDA Preprocessing (`src/preprocess/cuda_preprocess.cu`):** Replaces CPU `cv::resize` + `cv::cvtColor` + `blobFromImage` (~15–25 ms) with one pixel-center-aligned CUDA kernel (`~0.25 ms`).
3. **ONNX Graph Surgery + `EfficientNMS_TRT` (`scripts/onnx_surgery_*.py`):** Fuses box decoding & GPU NMS inside TensorRT, shrinking GPU→CPU readback by **`~390×`** (`2.82 MB → ~7.2 KB`).
4. **Race-Free Ping-Pong Double Buffering (`include/pipeline/double_buffered_pipeline.hpp`):** Overlaps Frame $t+1$'s H2D + preprocess on Stream 1 with Frame $t$'s TensorRT execution on Stream 0 via a `cudaEvent_t` guard (zero duplicate VRAM).

---

## Phase 1 Validation Summary (Tests 1–4 & NVDEC)

Every subsystem was validated on real multi-resolution traffic & wildlife videos (`720p`, `1080p`, `1440p`, `4K`, and `608×1080` portrait). Full tables, forensic root causes, and verbatim logs are linked per test:

| Validation Pillar | Scope & Key Fix Verified | Headline Result | Detailed Report |
| :--- | :--- | :--- | :--- |
| **Test 1 — Numerical Parity** | `PyTorch FP32` vs. `C++ TRT FP16` across 5 resolutions; fixed pixel-center bilinear alignment in `cuda_preprocess.cu` (`+0.10` IoU, `35–43×` tighter `\|dScore\|`) | **`0.976–0.995` Mean IoU**, `0` missed core boxes on both `sm_86` & `sm_89` | [phase1_test_01_finding.md](./artifacts/docs/testing/phase1_test_01_finding.md) |
| **Test 2 — INT8 Calibration Audit** | Decoded `calibration.cache` hex scales to diagnose `0%` KL-divergence collapse (gray-bar & Sigmoid clipping); solved with `MinMax` + stem/head pinning (`TRT 10`) & Q/DQ `QuantizeBias: False` (`TRT 11`) | **TRT 10:** `92.42%` recall / `0.9547` IoU (`587.7 FPS`)<br>**TRT 11 Q/DQ:** **`98.04%` recall / `0.24%` FP / `0.9676` IoU (PASS)** | [phase1_test_02_finding.md](./artifacts/docs/testing/phase1_test_02_finding.md) |
| **Test 3 — Live Video Pipeline** | `NVDEC (h264_cuvid) → OS Pipe → DoubleBufferedPipeline → Annotated MP4` across `720p`–`4K`, `1`-frame edge test, and `200×` crowd stress (`frame_17.png`) | **RTX 3050:** `774 FPS` (`720p`), `537 FPS` (`1080p`), `288 FPS` (`4K`), `498 FPS` crowd (`p99 2.23 ms`); proved `5.3–7.4×` 4K pipe tax | [phase1_test_03_finding.md](./artifacts/docs/testing/phase1_test_03_finding.md) |
| **Test 4 — 4-Way Capstone** | Isolated-process benchmark (`PyTorch`, `ORT`, `C++ FP16`, `C++ INT8`) over 500 real `1080p` frames across two days and two GPUs | **RTX 3050:** `587.7 FPS` INT8 (`2.69×`, `p99 2.27 ms`) / `528.4 FPS` FP16 (`0.01 ms` drift)<br>**RTX 4050 WSL2:** `251.1 FPS` FP16 (`6.60×` vs. PyTorch) | [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) |
| **4K @ 120 FPS NVDEC Study** | Hardware VRAM decode vs. OpenCV/FFmpeg CPU decode (`500` frames `3840×2160`) | **H.265 `hevc_cuvid`:** **`442 FPS`** (`2.26 ms`, `0.09` CPU cores, `144×` less CPU time than FFmpeg CPU; `519.2 FPS` on `sm_89`) | [phase1_benchmark_and_systems_deep_dive.md](./artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md) |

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
│   └── main.cpp                             # CLI: --build, --image-bgr, --video, --bench-real-bgr
├── scripts/
│   ├── build.sh                             # Portable one-command CMake preset builder
│   ├── export_yolo_onnx.py                  # Dynamic-batch YOLOv8 ONNX export
│   ├── onnx_surgery_*.py & onnx_convert_fp16.py # Graph surgery, EfficientNMS_TRT & TRT 11 FP16
│   ├── onnx_quantize_qdq_int8.py            # TRT 11+ strongly-typed MinMax Q/DQ INT8 + NMS
│   ├── prepare_calib_set.py                 # 75%/25% temporal split (.cbgr calib + unseen .jpg val)
│   ├── plot_phase1_benchmarks.py            # Reproduces README benchmark figures under artifacts/docs/assets/
│   └── phase1_tests/                        # 01_verify_parity.py .. 04_capstone_benchmark.py
└── artifacts/docs/                          # Findings, charts, per-GPU scoreboards & Phase 2 roadmap
```

---

## Quick Start: Build & Reproduce

```bash
# 1. Export raw ONNX & graft EfficientNMS_TRT
conda activate football
mkdir -p artifacts/onnx_files
python3 scripts/export_yolo_onnx.py --model yolov8n.pt --output artifacts/onnx_files/yolov8n_raw.onnx --imgsz 640 --dynamic
python3 scripts/onnx_surgery_step1_slice.py
python3 scripts/onnx_surgery_step2_coords.py
python3 scripts/onnx_surgery_efficient_nms.py

# 2. Build C++20 / CUDA runner (auto-detects sm_86/sm_89 & TRT 10/11)
./scripts/build.sh

# 3a. Build engines — TensorRT 10 (e.g., RTX 3050 / Native Linux)
./build/tensorrt_engine_runner --build --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx --engine artifacts/yolov8n_efficient_nms.engine
python3 scripts/prepare_calib_set.py
./build/tensorrt_engine_runner --build --int8 --calib-dir data/test_suite/calib_bgr \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx --engine artifacts/yolov8n_int8.engine

# 3b. Build engines — TensorRT 11+ Strongly-Typed (e.g., RTX 4050 / WSL2)
python3 scripts/onnx_convert_fp16.py
./build/tensorrt_engine_runner --build --onnx artifacts/onnx_files/yolov8n_efficient_nms_fp16.onnx --engine artifacts/yolov8n_efficient_nms_fp16.engine
python3 scripts/prepare_calib_set.py
python3 scripts/onnx_quantize_qdq_int8.py
./build/tensorrt_engine_runner --build --onnx artifacts/onnx_files/yolov8n_efficient_nms_qdq_int8.onnx --engine artifacts/yolov8n_int8.engine

# 4. Run validation suite (Tests 1 -> 4) & regenerate README plots
python3 scripts/phase1_tests/01_verify_parity.py --images data/test_suite/images
python3 scripts/phase1_tests/02_audit_int8_accuracy.py
python3 scripts/phase1_tests/03_run_video_pipeline.py --video data/highway_alot_car.mp4 --engine artifacts/yolov8n_int8.engine
python3 scripts/phase1_tests/04_capstone_benchmark.py --video data/highway_alot_car.mp4 \
  --report-md artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md
python3 scripts/plot_phase1_benchmarks.py
```

---

## Documentation & Forensics Index

| Document | Contents |
| :--- | :--- |
| [phase1_benchmark_and_systems_deep_dive.md](./artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md) | Concurrency bug fixes, GCC linker forensics, 4K120 NVDEC H.264 vs. H.265, WDDM study |
| [phase1_benchmark_commands_playbook.md](./artifacts/docs/phase_completion/phase1_benchmark_commands_playbook.md) | Reproducible command playbook for fresh `sm_86` / `sm_89` machines |
| [phase1_real_task_testing_and_calibration_guide.md](./artifacts/docs/testing/phase1_real_task_testing_and_calibration_guide.md) | 4-pillar real-task validation & calibration specification |
| [phase1_test_01_finding.md](./artifacts/docs/testing/phase1_test_01_finding.md) | Test 1 numerical parity & pixel-center bilinear fix (`RTX 3050` + `RTX 4050`) |
| [phase1_test_02_finding.md](./artifacts/docs/testing/phase1_test_02_finding.md) | Test 2 `calibration.cache` forensics, `TRT 10` MinMax & `TRT 11` Q/DQ INT8 PASS |
| [phase1_test_03_finding.md](./artifacts/docs/testing/phase1_test_03_finding.md) | Test 3 live multi-res video (`720p`→`4K`), crowd stress & CPU-pipe collapse (`RTX 3050` + `RTX 4050`) |
| [phase1_test_04_findings.md](./artifacts/docs/testing/phase1_test_04_findings.md) | Test 4 capstone 4-way benchmark, cross-day `p99` stability & full cross-GPU analysis |
| [phase1_capstone_rtx3050_sm86.md](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx3050_sm86.md) • [phase1_capstone_rtx4050_sm89.md](./artifacts/docs/testing/benchmarks/phase1_capstone_rtx4050_sm89.md) | Archived per-GPU Test 4 capstone scoreboards |
| [rtx4050_antigravity_handoff.md](./artifacts/docs/testing/rtx4050_antigravity_handoff.md) | Multi-GPU test organization & TRT 11.4+ handoff playbook |

---

## Roadmap

- [x] **Phase 1 (Weeks 1–4): High-Throughput Edge Deployment & C++20 TensorRT Engine** — Verified end-to-end across `sm_86` (`587.7 FPS` INT8 / `528.4 FPS` FP16) and `sm_89` (`971.8 FPS` `trtexec` / `98.04%` Q/DQ INT8 recall).
- [ ] **Phase 2 (Weeks 5–8): Multi-Camera MOT, Cross-Camera Re-ID & Video Analytics** — DeepStream `NVMM` zero-copy RTSP multiplexing (`batch=4..10`), C++20 `Eigen` 8-D Kalman Filter + `lapjv` BoT-SORT, OSNet Re-ID + FAISS global IDs, zone/dwell/KDE heatmaps ([DETAILED_LEARNING_PLAN_PHASE2.md](./artifacts/docs/phasewise_learning_docs/DETAILED_LEARNING_PLAN_PHASE2.md)).
