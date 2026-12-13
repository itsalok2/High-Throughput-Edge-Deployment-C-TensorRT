# Phase 1 Complete Benchmark & Reproducibility Playbook (New Laptop / RTX 4050 Guide)

Run every command below **from the repository root** after cloning/pulling the repo on a new NVIDIA GPU machine (e.g., **RTX 4050 Laptop — Ada Lovelace `sm_89`**).

> **Important:** Never reuse `.engine` files or `build/` folders from another GPU (`RTX 3050 = sm_86` vs. `RTX 4050 = sm_89`). Always regenerate ONNX, rebuild the C++ binary, and recompile `.engine` files natively on the target GPU.

---

## 0. Environment & Hardware Verification

Verify your GPU driver, CUDA compiler, TensorRT, and FFmpeg NVDEC/NVENC support first:

```bash
# 1. Check GPU model, VRAM, and NVIDIA driver version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 2. Check CUDA compiler & host GCC version
nvcc --version
g++ --version

# 3. Check TensorRT CLI & library path
which trtexec || ls -l /opt/tensorrt/bin/trtexec

# 4. Check FFmpeg NVIDIA hardware decoders (cuvid) & encoders (nvenc)
ffmpeg -hide_banner -hwaccels
ffmpeg -hide_banner -decoders | grep -E "h264_cuvid|hevc_cuvid"
ffmpeg -hide_banner -encoders | grep -E "hevc_nvenc"
```

### Troubleshooting Notes (Linux / Debian 13 / Ubuntu)
* **`glibc 2.41` `EXECSTACK` error on TensorRT 10.7:**
  ```bash
  sudo apt install -y patchelf
  sudo patchelf --clear-execstack /opt/tensorrt/lib/libnvinfer_builder_resource.so.10.7.0
  ```
* **`undefined reference to '__cxa_call_terminate'` during CMake linking (GCC 14 vs. `nvcc` GCC 13 mismatch):**
  Pass `-DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13` to `cmake` in Stage 3 below.

---

## 1. Generate ONNX Model & Graft `EfficientNMS_TRT` (Python)

Activate your Python/Conda environment (with `ultralytics`, `onnx`, `onnxsim`, `onnx_graphsurgeon`, `opencv-python` installed), then run all 4 scripts from the repo root:

```bash
mkdir -p artifacts/onnx_files

# Step 5: Export clean YOLOv8n ONNX with dynamic batch size
python3 scripts/export_yolo_onnx.py \
  --model yolov8n.pt \
  --output artifacts/onnx_files/yolov8n_raw.onnx \
  --imgsz 640 \
  --dynamic

# Step 6: Transpose [B, 84, 8400] -> [B, 8400, 84] and slice boxes & scores
python3 scripts/onnx_surgery_step1_slice.py

# Step 7: Convert box coords from [cx, cy, w, h] -> [x1, y1, x2, y2]
python3 scripts/onnx_surgery_step2_coords.py

# Step 8: Graft NVIDIA EfficientNMS_TRT GPU plugin node
python3 scripts/onnx_surgery_efficient_nms.py
```

*Expected output file:* `artifacts/onnx_files/yolov8n_efficient_nms.onnx`

---

## 2. Standalone `trtexec` Baseline Benchmark (No Preprocessing)

Measures raw TensorRT GPU compute + `640×640` copy speed to establish the theoretical ceiling on your GPU:

```bash
# FP16 standalone benchmark
trtexec --onnx=artifacts/onnx_files/yolov8n_efficient_nms.onnx --fp16

# (Optional) INT8 standalone benchmark
trtexec --onnx=artifacts/onnx_files/yolov8n_efficient_nms.onnx --int8 --fp16
```

**What to record from `trtexec` output:**
* `Throughput` (`qps` / FPS)
* `GPU Compute Time` (`mean` & `percentile(99%)`)
* `H2D Latency` & `D2H Latency`
* `Latency` (`mean` & `percentile(99%)` end-to-end)

---

## 3. Compile C++20 / CUDA TensorRT Engine Runner (`CMake`)

`CMakeLists.txt` already targets both `sm_86` (RTX 3050) and `sm_89` (RTX 4050).

```bash
# Clean any stale cache from another machine
rm -rf build

# Standard configure (Ubuntu / matching GCC)
cmake -B build -DCMAKE_BUILD_TYPE=Release

# OR on Debian 13 (GCC 14 system compiler + GCC 13 nvcc host compiler):
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13

# Compile in parallel across all CPU cores
cmake --build build -j
```

*Expected output binary:* `./build/tensorrt_engine_runner`

---

## 4. Build & Benchmark C++ TensorRT Engines (Full 1080p Pipeline)

Tests the complete end-to-end C++ pipeline (`1920×1080` pinned RAM → PCIe `cudaMemcpyAsync` → fused CUDA bilinear letterbox/BGR→RGB/normalize/CHW kernel → TensorRT + `EfficientNMS_TRT` → ping-pong double buffering → D2H readback → un-letterbox):

### A. FP16 Engine Build & 200-Frame Benchmark
```bash
# 1. Compile ONNX -> GPU-specific FP16 .engine (~1-2 min)
./build/tensorrt_engine_runner \
  --build \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_efficient_nms.engine

# 2. Run 200-frame double-buffered benchmark (with 20 warmup frames)
./build/tensorrt_engine_runner \
  --engine artifacts/yolov8n_efficient_nms.engine
```

### B. INT8 Engine Build & 200-Frame Benchmark
```bash
# 1. Compile ONNX -> GPU-specific INT8 .engine (runs Int8EntropyCalibrator2)
./build/tensorrt_engine_runner \
  --build --int8 \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_int8.engine

# 2. Run 200-frame double-buffered INT8 benchmark
./build/tensorrt_engine_runner \
  --engine artifacts/yolov8n_int8.engine
```

**What to record:**
* `Loaded engine size` (`MiB`) and `GPU` VRAM (`MiB`)
* `Avg`, `p50`, `p90`, `p95`, `p99` (`ms`)
* `Throughput` (`FPS`)

---

## 5. 4K @ 120 FPS Video Decoding Benchmarks (CPU vs. NVIDIA NVDEC)

Requires `data/4k_120fps_30s.mp4` (`3840×2160`, H.264, `120 FPS`). *(Note: `data/` is git-ignored, so copy `data/4k_120fps_30s.mp4` to the new laptop first.)*

### Verify Video Metadata
```bash
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 data/4k_120fps_30s.mp4
```

### Test 1 — Beginner Baseline: OpenCV CPU Decode (`YUV420 → BGR24` on CPU)
```bash
python3 -c '
import cv2, time
cap = cv2.VideoCapture("data/4k_120fps_30s.mp4")
n, t0 = 0, time.perf_counter()
while n < 500 and cap.read()[0]: n += 1
dt = time.perf_counter() - t0
print(f"OpenCV CPU: {n} 4K frames in {dt:.2f}s -> {n/dt:.1f} FPS ({dt/n*1000:.2f} ms/frame)")
'
```

### Test 2 — Multi-Core Software CPU Decode: FFmpeg CPU (Raw YUV, No BGR Copy)
```bash
ffmpeg -benchmark -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```
*Watch `utime / rtime` = number of CPU cores pegged at 100%, and `maxrss` = peak RAM.*

### Test 3 — NVIDIA NVDEC Hardware Decode: H.264 Zero-Copy VRAM (`h264_cuvid`)
```bash
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda \
  -c:v h264_cuvid -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```
* `-hwaccel cuda`: Uses NVIDIA GPU hardware acceleration.
* `-c:v h264_cuvid`: Routes H.264 bitstream to dedicated NVDEC silicon.
* `-hwaccel_output_format cuda`: Keeps decoded 4K frames inside GPU VRAM (0 PCIe transfer).

### Test 4 — NVDEC Diagnostic: Hardware Downscaler + Surface Queue (`-surfaces 16 -resize`)
Proves whether NVDEC is limited by VRAM write bandwidth or by the H.264 bitstream decoder silicon clock:
```bash
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda \
  -c:v h264_cuvid -surfaces 16 -resize 640x360 \
  -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```

### Test 5 — Production Codec Upgrade: Transcode to H.265 (`hevc_nvenc`) & Benchmark NVDEC H.265 (`hevc_cuvid`)
```bash
# 1. Convert 500 frames to 4K H.265 using GPU hardware encoder (NVENC)
ffmpeg -y -hwaccel cuda -hwaccel_output_format cuda \
  -c:v h264_cuvid -i data/4k_120fps_30s.mp4 \
  -frames:v 500 -c:v hevc_nvenc -cq 24 /tmp/test_4k_hevc.mp4

# 2. Benchmark NVDEC decoding 4K H.265 (zero-copy GPU VRAM)
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda \
  -c:v hevc_cuvid -i /tmp/test_4k_hevc.mp4 -f null -
```

*(Bonus — See the PCIe copy penalty directly: re-run Test 3 or Test 5 **without** `-hwaccel_output_format cuda` so decoded 4K frames get copied back over PCIe to CPU RAM, and compare the FPS drop!)*

---

## 6. Cross-GPU Comparison Scoreboard (RTX 3050 vs. RTX 4050)

Measured results comparing **RTX 3050 (Native Debian 13, CUDA 12.4, TRT 10.7)** vs. **RTX 4050 (WSL2 Ubuntu 22.04, CUDA 12.8, TRT 11.4)**:

| Benchmark Metric | RTX 3050 6GB (`sm_86`, Native Linux) | RTX 4050 6GB (`sm_89`, WSL2 / TRT 11.4) |
| :--- | :--- | :--- |
| **`trtexec` FP16 Throughput** | `572.4 FPS` (`1.74 ms` GPU / `1.81 ms` p99) | **`1,085.5 FPS`** (`0.92 ms` GPU / `1.15 ms` p99, **1.90× faster!**) |
| **C++ Engine FP16 (1080p → 640)** | `1.90 ms` avg \| `2.12 ms` p99 \| `526.3 FPS` \| `83 MiB` | `3.72 ms` avg \| `6.60 ms` p99 \| `268.6 FPS` \| `92 MiB` *(WSL2 WDDM H2D tax)* |
| **C++ Engine INT8 (1080p → 640)** | `1.41 ms` avg \| `2.02 ms` p99 \| `710.6 FPS` \| `67 MiB` | *(TRT 11 uses strongly-typed Q/DQ ONNX instead of legacy calibrator)* |
| **4K Decode — OpenCV CPU (H.264)** | `120.4 FPS` (`8.30 ms/frame`) | *(pending `data/4k_120fps_30s.mp4`)* |
| **4K Decode — FFmpeg CPU (H.264)** | `307 FPS` (`3.26 ms`, `utime=14.26s` / 8.8 cores) | *(pending `data/4k_120fps_30s.mp4`)* |
| **4K Decode — NVDEC H.264 (`h264_cuvid`)** | `198 FPS` (`5.05 ms`, `utime=0.077s` / 3% core) | *(pending `data/4k_120fps_30s.mp4`)* |
| **4K Decode — NVDEC H.265 (`hevc_cuvid`)** | `442 FPS` (`2.26 ms`, `utime=0.099s` / 9% core, `3.68×`) | **`519.2 FPS`** (`1.93 ms`, `utime=0.103s` / 11% core, `4.34×`, `148 MB` RAM) |

---

## 7. TensorRT 11+ (Strongly-Typed) & Cross-Laptop Commands

On **TensorRT 11.4+** (RTX 4050 laptop), legacy `--fp16` / `--int8` builder flags are removed—precision comes directly from the ONNX graph's tensor types:

```bash
# 1. Convert yolov8n_raw.onnx body to FP16 (keep FP32 I/O + EfficientNMS_TRT)
conda activate football
python3 scripts/onnx_convert_fp16.py

# 2. Cross-laptop auto-build (auto-detects GPU arch, /usr/local/cuda, TRT 10/11, GCC 13 on Debian 13)
./scripts/build.sh

# 3. Build FP16 .engine & run 200-frame C++ benchmark
./build/tensorrt_engine_runner --build \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms_fp16.onnx \
  --engine artifacts/yolov8n_efficient_nms_fp16.engine

./build/tensorrt_engine_runner \
  --engine artifacts/yolov8n_efficient_nms_fp16.engine

# 4. Standalone trtexec benchmark on the built engine
/opt/tensorrt/bin/trtexec \
  --loadEngine=artifacts/yolov8n_efficient_nms_fp16.engine \
  --shapes=images:1x3x640x640
```
