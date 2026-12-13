# Phase 1 Engineering Deep-Dive: C++ TensorRT Benchmarks, Concurrency, Build Forensics & 4K @ 120 FPS Decoding (OpenCV CPU vs. NVIDIA NVDEC)

This document captures **every technical detail, measured benchmark, mathematical proof, and systems-level lesson** from completing Phase 1 of the High-Throughput Edge Deployment & C++ TensorRT pipeline.

---

## 1. Testbed & Environment Specifications

| Component | Exact Specification |
| :--- | :--- |
| **OS** | Debian GNU/Linux 13 (`trixie`), `glibc 2.41` |
| **GPU** | NVIDIA GeForce RTX 3050 6GB Laptop GPU (`Ampere`, `sm_86`, 6,144 MiB VRAM, 1× NVDEC engine) |
| **NVIDIA Driver** | `550.163.01` |
| **CUDA Toolkit** | `12.4` (`nvcc` host compiler: `g++-13`) |
| **TensorRT** | `10.7.0` (installed in `/opt/tensorrt`) |
| **C++ Standard** | C++20 / CUDA C++20 (`-O3 --use_fast_math`) |
| **Model** | `yolov8n_efficient_nms.onnx` (YOLOv8n + ONNX Graph Surgery: Transpose → Slice → `cxcywh`→`x1y1x2y2` → `EfficientNMS_TRT`) |
| **Test 4K Video** | `data/4k_120fps_30s.mp4` (`3840×2160`, H.264, `120 FPS`, `3,600 frames`, 55 MB compressed) |

---

## 2. End-to-End Phase 1 Pipeline Architecture

### Data Flow & Resolution Transformations
A common question is: *"Are we processing `1920×1080` or `640×640`?"*  
**Answer: Both—in two distinct stages**, matching real-world production edge pipelines:

```text
[CPU Pinned RAM: 1920×1080×3 uint8 BGR = 6.22 MB/frame]
          │
          │  1. cudaMemcpyAsync (Host -> Device, single-copy PCIe DMA)
          ▼
[GPU VRAM: d_raw_frame (1920×1080×3 uint8 BGR)]
          │
          │  2. Fused CUDA Kernel (cuda_preprocess.cu, ~0.25 ms)
          │     • Inverse affine letterbox (aspect-ratio preserved, gray 114/255 bars)
          │     • Bilinear interpolation resize: 1920×1080 -> 640×640
          │     • Color swap: BGR -> RGB
          │     • Normalize: [0, 255] -> [0.0, 1.0]
          │     • Layout transpose: HWC uint8 -> CHW planar float32
          ▼
[GPU VRAM: d_input_tensor (1×3×640×640 float32 = 4.92 MB)]
          │
          │  3. TensorRT Engine (FP16 or INT8) + Fused EfficientNMS_TRT (<0.2 ms)
          ▼
[GPU VRAM: num_detections, detection_boxes, detection_scores, detection_classes]
          │
          │  4. cudaMemcpyAsync (Device -> Host, tiny ~7 KB readback)
          ▼
[CPU Pinned RAM: Un-letterbox boxes via inverse affine matrix]
          │     det.x = v[0] * box_x + v[2]   (640×640 -> 1920×1080 pixel coords)
          ▼
[Final Bounding Boxes in Original 1920×1080 Coordinates]
```

### Where Do the 200 Benchmark Frames Come From?
In `1_learning/src/main.cpp`:
```cpp
constexpr int NUM_FRAMES = 200;
for (int i = 0; i < NUM_FRAMES; ++i) {
    uint8_t* ptr = pipeline.get_next_input_host_ptr();
    std::memset(ptr, 120 + (i % 20), RAW_W * RAW_H * 3); // 6.22 MB synthetic 1080p frame
    pipeline.submit_frame_async();
    auto dets = pipeline.collect_results();
}
pipeline.flush_last();
```
* There is **no camera or disk video read** inside this benchmark loop.
* `std::memset` writes `1920 × 1080 × 3 = 6,220,800 bytes (~6.22 MB)` of solid gray pixels (`120..139`) directly into page-locked (pinned) host RAM every iteration.
* **Purpose:** Isolates pure **CPU write + PCIe DMA + CUDA preprocessing + TensorRT inference + D2H readback** speed without disk I/O or camera FPS caps skewing the GPU numbers.

---

## 3. Subtle Concurrency Bugs Fixed in Step 14 (`DoubleBufferedPipeline`)

Two subtle concurrency flaws existed in the naive double-buffered design and were fixed in `1_learning/include/pipeline/double_buffered_pipeline.hpp`:

### Bug 1: Slot-Index Stall (Accidental Sequential Execution)
* **The Bug:** `submit_frame_async()` submitted `slots_[active_slot_idx_]` (e.g., Slot `0`), then toggled `active_slot_idx_` (`0 → 1`). Immediately afterward, `collect_results()` computed `1 - active_slot_idx_` (`1 - 1 = 0`) and called `cudaStreamSynchronize(slots_[0].stream)`.
* **Why It Broke Pipelining:** `slots_[0]` was the **frame just submitted**, not the older frame! Blocking on Slot `0` forced Frame `t` to finish completely before Frame `t+1` could even start—collapsing the double buffer back into a single-stream sequential loop.
* **The Fix:**
  * `collect_results()` now collects **`slots_[active_slot_idx_]`** (the *older* in-flight slot after the flip):
    * **Frame 0:** Submit Slot `0` → flip `active = 1` → `collect_results()` checks Slot `1` (`is_busy == false`) → returns immediately while Frame 0 runs on GPU!
    * **Frame 1:** Submit Slot `1` → flip `active = 0` → `collect_results()` syncs Slot `0` **while Frame 1 is simultaneously executing on the GPU!**
  * Added **`flush_last()`** (`collect_slot(1 - active_slot_idx_)`) after the loop ends to cleanly drain the final frame still in flight.

### Bug 2: Shared `nvinfer1::IExecutionContext` Data Race
* **The Bug:** Both CUDA streams called `engine_->set_tensor_address(...)` and `engine_->enqueue_async(slot.stream)` on the **same single `IExecutionContext`**. TensorRT's `IExecutionContext` owns a shared internal activation scratchpad; running two streams concurrently on the same context causes memory corruption / overwritten tensor bindings.
* **The Fix (Zero-Extra-VRAM Option for 6 GB GPU):**
  * Added a lightweight `cudaEvent_t trt_done_event_` (`cudaEventDisableTiming`) to serialize *only* the TensorRT execution window across slots:
    ```cpp
    CUDA_CHECK(cudaStreamWaitEvent(slot.stream, trt_done_event_, 0));
    engine_->set_tensor_address(...);
    engine_->enqueue_async(slot.stream);
    CUDA_CHECK(cudaEventRecord(trt_done_event_, slot.stream));
    ```
  * **Result:** Zero race conditions, zero duplicate activation VRAM, while **H2D PCIe copies, fused CUDA preprocessing, and D2H readbacks still overlap freely** with TensorRT execution on the other stream.
  * *(Alternative on high-VRAM GPUs: give each `PipelineSlot` its own `IExecutionContext` created from the shared, immutable `ICudaEngine`.)*

---

## 4. Build & Linker Forensics (Debian 13 GCC 14 vs. GCC 13)

### Issue 1: `undefined reference to '__cxa_call_terminate'`
* **Symptom:** All `.cpp` and `.cu` files compiled cleanly, but linking failed at `[100%] Linking CXX executable tensorrt_engine_runner` on `readCalibrationCache` and `writeCalibrationCache`.
* **Root Cause Forensic Trail:**
  1. Compiler warnings showed URLs for **`gcc-14.2.0`** (`/usr/bin/c++` defaulted to GCC 14).
  2. GCC 14 introduced `__cxa_call_terminate` in `libstdc++.so.6.0.33` for `noexcept` functions that invoke potentially throwing code (such as `std::ifstream` / `std::ofstream`).
  3. Inspecting `build/CMakeFiles/tensorrt_engine_runner.dir/link.txt` revealed the smoking gun:
     ```text
     /usr/bin/c++ ... -L/usr/lib/gcc/x86_64-linux-gnu/13 ...
     ```
  4. Because Debian's `nvcc` uses **GCC 13** as its host compiler, CMake prepended `-L/usr/lib/gcc/x86_64-linux-gnu/13`, forcing `/usr/bin/ld` to link GCC 13's older `libstdc++` (which lacks `__cxa_call_terminate`) against GCC 14 object files.
* **Fix:** Align CMake's C/C++ compiler with `nvcc`'s GCC 13 host compiler:
  ```bash
  rm -rf build
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
  cmake --build build -j
  ```

### Issue 2: Registering `EfficientNMS_TRT` Plugin
* Because `yolov8n_efficient_nms.onnx` contains NVIDIA's custom plugin node `EfficientNMS_TRT`:
  * Link `libnvinfer_plugin.so` (`nvinfer_plugin`) in `CMakeLists.txt`.
  * Include `<NvInferPlugin.h>` and call `initLibNvInferPlugins(nullptr, "");` at startup in `main.cpp`.

### Issue 3: Debian 13 (`glibc 2.41`) `EXECSTACK` Flag
* If TensorRT 10.7 fails to load `libnvinfer_builder_resource.so.10.7.0` with `cannot enable executable stack`:
  ```bash
  sudo patchelf --clear-execstack /opt/tensorrt/lib/libnvinfer_builder_resource.so.10.7.0
  ```

---

## 5. Measured TensorRT C++ Benchmarks (RTX 3050 6GB Laptop)

### Full Comparison Table

| Metric | `trtexec` FP16 (No Preproc) | **Our C++ Engine — FP16** | **Our C++ Engine — INT8** | INT8 vs. FP16 Delta |
| :--- | :--- | :--- | :--- | :--- |
| **Input Resolution** | `640×640` (raw tensor) | **`1920×1080` → `640×640`** | **`1920×1080` → `640×640`** | Full 1080p fused CUDA |
| **Engine File Size** | — | `9 MiB` | **`6 MiB`** | **-33% smaller** |
| **TRT GPU VRAM** | — | `83 MiB` | **`67 MiB`** | **-19% less** (`1.1%` of 6 GB) |
| **Avg Latency** | `2.28 ms` *(1.74 ms GPU only)* | `1.90 ms` | **`1.41 ms`** | **1.35× faster (-26%)** |
| **p50 (Median)** | — | `1.84 ms` | **`1.45 ms`** | **-21%** |
| **p90** | — | `2.05 ms` | **`1.49 ms`** | **-27%** |
| **p95** | — | `2.06 ms` | **`1.50 ms`** | **-27%** |
| **p99 (Tail SLA)** | `2.35 ms` *(1.81 ms GPU only)* | `2.12 ms` | **`2.02 ms`** | Tighter, small OS/PCIe tail |
| **Throughput (FPS)** | `572.4 FPS` *(no preproc)* | **`526.3 FPS`** | **`710.6 FPS`** | **+184.3 FPS** |
| **% of 120 FPS Budget (`8.33 ms`)** | `27.4%` | **`22.8%`** | **`16.9%`** | **`~6.92 ms` free headroom!** |

---

### Deep-Dive Interpretation of Every Number

#### A. What Are `p50`, `p90`, `p95`, and `p99`?
**`p` stands for Percentile.** When we collect 200 frame times and sort them from fastest to slowest (`std::sort`):
* **`p50` (Median):** 50% of frames finished faster than this value.
* **`p90` / `p95`:** 90% / 95% of frames finished faster than this value.
* **`p99` (Tail Latency):** **99% of frames** finished faster than this value (only the worst 1% of frames were slower).
* **Why `p99` matters more than `Avg`:** If 99 frames take `1 ms` and 1 frame stalls for `100 ms`, `Avg` is only `2 ms` (hiding a visible stutter/dropped frame!). `p99` immediately exposes jitter and stalls. Real-time edge SLAs are always judged on `p99`.

#### B. Why Did Our Full 1080p C++ FP16 Engine (`1.90 ms`) Beat `trtexec` End-to-End (`2.28 ms`)?
1. **Ping-Pong Double Buffering Hid Copy + Preprocessing Overhead:**  
   While Stream 1 runs TensorRT (`~1.74 ms`) on Frame `t-1`, Stream 0 overlaps the `6.22 MB` H2D PCIe transfer + fused CUDA preprocessing kernel (`~0.25 ms`) for Frame `t`. Net overhead above raw GPU compute is only **`~0.16 ms`**!
2. **Throughput Period vs. Single-Frame Latency (Important Systems Distinction):**  
   Because each loop iteration submits Frame `t` and collects Frame `t-1`, the measured `1.90 ms` (FP16) / `1.41 ms` (INT8) is the **inter-frame throughput period** (`1 / FPS`). Any single individual frame remains in flight across ~2 pipeline stages (~`3.8 ms` FP16 / ~`2.8 ms` INT8 from camera capture to boxes ready). In video streaming, pipelining trades ~1 frame of latency (~1.5 ms) for massive throughput gains.

#### C. Why Wasn't INT8 a Full 2× Speedup (`1.90 ms → 0.95 ms`)? — Amdahl's Law
INT8 **only** accelerates the neural network layers on Tensor Cores. It does **not** accelerate:
1. CPU `std::memset` of `6.22 MB`
2. PCIe H2D DMA transfer of `6.22 MB`
3. Fused CUDA preprocessing kernel (`1920×1080 → 640×640`)
4. D2H readback + un-letterboxing loop

Once TensorRT compute shrinks to ~`1.0 ms` under INT8, **memory movement** becomes a larger slice of total time (Amdahl's Law). That is also why INT8 shows a slight gap between `p95 = 1.50 ms` and `p99 = 2.02 ms`: tiny ~0.5 ms OS scheduler or PCIe bus hiccups become visible once GPU compute is ultra-fast.

#### D. Why Did VRAM Only Drop 19% (`83 → 67 MiB`) Instead of ~65%?
`yolov8n` is an ultra-small nano model (`3.2M` parameters), so a large fraction of `83 MiB` is fixed CUDA/TensorRT context overhead rather than weights/activations. On larger models (`yolov8m/l/x`, `Depth-Anything-V2`, `SAM 2`), weights and activation feature maps dominate VRAM, making INT8's percentage VRAM reduction much larger (45–65%).

#### E. Production Accuracy Caveat for INT8
* Your INT8 **speed (`1.41 ms` / `710.6 FPS`) and VRAM (`67 MiB`) are 100% real hardware measurements**.
* However, `Int8EntropyCalibrator2` in Step 13 calibrated on unpopulated `host_batch_buffer_` data (zeros) rather than real representative camera images.
* **Before deploying INT8 in production**, populate `host_batch_buffer_` with 100–500 real preprocessed calibration images (representative of target lighting/scenes) so KL-divergence computes accurate per-layer activation thresholds. Your **FP16 engine (`1.90 ms` / `526.3 FPS`)** already retains full accuracy with zero calibration needed.

---

## 6. 4K @ 120 FPS Video Decoding Benchmark: OpenCV CPU vs. FFmpeg CPU vs. NVIDIA NVDEC

### The Core Problem: Why 4K Breaks CPU Pipelines
A compressed `.mp4` (H.264) frame is tiny (~15 KB), but once decoded into raw RGB/BGR pixels:
$$\text{1 raw 4K frame} = 3840 \times 2160 \times 3\text{ bytes} = 24,883,200\text{ bytes} \approx \mathbf{24.9\text{ MB / frame}}$$
$$\text{Raw 4K bandwidth at 120 FPS} = 24.9\text{ MB} \times 120 = \mathbf{2.99\text{ GB/s}}$$
$$\text{120 FPS Time Budget} = \frac{1000\text{ ms}}{120} = \mathbf{8.33\text{ ms / frame}}$$

* Copying **24.9 MB** across the PCIe bus from CPU RAM to GPU VRAM (`cudaMemcpyAsync`) takes **~2.0–2.5 ms per frame**—which is **longer than your entire INT8 TensorRT model (`1.41 ms`)**!
* **The Irony:** Moving the uncompressed 4K image across the PCIe cable takes more time than running the entire deep neural network.

---

### Commands Executed (500 Real 4K H.264 Frames from `data/4k_120fps_30s.mp4`)

**1. Beginner ("Noob") Approach — OpenCV CPU Decode (+ CPU YUV420→BGR24 Conversion):**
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

**2. Software Multi-Core CPU Decode — FFmpeg CPU (Raw YUV420, No BGR Conversion):**
```bash
ffmpeg -benchmark -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```

**3. Production ("Pro") Approach — NVIDIA NVDEC Hardware Decode (Zero-Copy GPU VRAM):**
```bash
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```
* `-hwaccel cuda`: Enables NVIDIA CUDA hardware acceleration.
* `-c:v h264_cuvid`: Routes H.264 decoding to the RTX 3050's dedicated **NVDEC** silicon chip.
* `-hwaccel_output_format cuda`: Keeps decoded 4K frames **inside GPU VRAM** (0 bytes copied back over PCIe!).

---

### Exact Measured Decode Results

| Metric | 1. OpenCV CPU (`cv2.VideoCapture`) | 2. FFmpeg CPU (Software H.264) | 3. NVDEC H.264 (`h264_cuvid`) | 4. **NVDEC H.265/HEVC (`hevc_cuvid`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Measured Decode FPS** | `120.4 FPS` | `307 FPS` | `198 FPS` | **`442 FPS`** (**2.23× vs H.264!**) |
| **Time per Frame** | `8.30 ms` | `3.26 ms` | `5.05 ms` | **`2.26 ms`** |
| **Real-Time Speed (`vs 120 FPS`)** | `1.00×` *(barely)* | `2.56×` | `1.65×` | **`3.68×` real-time!** |
| **Wall Time (`rtime`, 500 frames)** | `4.15 s` | `1.628 s` | `2.525 s` | **`1.131 s`** |
| **User CPU Time (`utime`)** | *(multi-core pegged)* | `14.259 s` | `0.077 s` (**185× less**) | **`0.099 s`** (**144× less!**) |
| **Kernel CPU Time (`stime`)** | — | `0.269 s` | `0.121 s` | **`0.033 s`** |
| **Active CPU Cores (`utime / rtime`)** | ~6–8 cores | `8.76 cores` @ 100%! | `0.03 cores` (3% of 1 core) | **`0.09 cores`** (9% of 1 core!) |
| **Peak System RAM (`maxrss`)** | High | `484 MB` (`483,948 KiB`) | `228 MB` (`227,952 KiB`) | **`228 MB`** (`228,408 KiB`, **-53%**) |
| **Where Decoded 4K Frame Lives** | CPU RAM (BGR) — needs PCIe copy! | CPU RAM (YUV) — needs BGR + PCIe! | **GPU VRAM — 0 ms PCIe copy!** | **GPU VRAM — 0 ms PCIe copy!** |

---

### Minute Analysis of What Those Benchmark Metrics Reveal

1. **Understanding `utime`, `stime`, `rtime`, and `maxrss`:**
   * **`rtime` (Real / Wall-Clock Time):** Total stopwatch time you waited (`1.628s` vs `2.525s`).
   * **`utime` (User CPU Time):** Sum of CPU seconds consumed across **all** CPU cores combined. When `utime > rtime`, multiple CPU cores were maxed out simultaneously (`14.259s / 1.628s = 8.76` full CPU cores pinned at 100%!).
   * **`stime` (System / Kernel Time):** Time spent in Linux OS kernel calls (file reads, driver ioctls).
   * **`maxrss` (Maximum Resident Set Size):** Peak physical system RAM used by the process.

2. **Why OpenCV CPU (`120.4 FPS` / `8.30 ms`) Fails 4K @ 120 FPS Immediately:**
   * OpenCV not only decodes H.264 on the CPU, it also converts every 4K frame from `YUV420` (12 bits/pixel) to `BGR24` (24 bits/pixel = `24.9 MB`) on the CPU.
   * That consumes **`8.30 ms`** out of your **`8.33 ms`** 120 FPS budget *before you even resize, transfer over PCIe, or run YOLO!*

3. **Why FFmpeg CPU (`307 FPS`) Is Misleading in Production:**
   * It only beat NVDEC's raw FPS by **burning nearly 9 CPU cores at 100%**, consuming **484 MB RAM**, skipping BGR conversion, and leaving the frames trapped in CPU RAM.
   * On an edge system running multi-camera tracking, RTSP networking, or a 2nd stream, saturating 9 CPU cores starves the entire machine.

4. **Why NVIDIA NVDEC (`198 FPS`, `utime = 0.077s`) Wins Completely:**
   * **Dedicated Silicon:** Your RTX 3050 has a physically separate hardware block (**NVDEC**) strictly for video decoding—it does **not** steal CUDA Cores or Tensor Cores from TensorRT!
   * **Why is NVDEC capped at ~198 FPS?** That is the physical clock ceiling of 1 Ampere NVDEC engine decoding 4K H.264 (`~5.05 ms/frame`).
   * **Massive Parallelism:** Because NVDEC, CUDA/Tensor Cores, and CPU are **three independent hardware engines**, they all execute simultaneously:
     * **NVDEC silicon:** Decodes 4K at `198 FPS` (`5.05 ms/frame`) directly into VRAM.
     * **CUDA + Tensor Cores:** Run fused CUDA preprocess + INT8 TensorRT at `~710 FPS` (`~1.4 ms/frame`).
     * **CPU:** Uses only **3% of 1 core** (`0.077s` total CPU time), staying 97% free for Kalman filtering, Re-ID, FAISS, and RTSP streaming.

---

## 6.5 Breaking Past the 198 FPS NVDEC Ceiling: Diagnostics, H.265 Proof & Production Tricks

Once we measured NVDEC H.264 capping at **`198 FPS` (`5.05 ms/frame`)**, the natural systems question became: ***"What is limiting NVDEC to 198 FPS, and how do production engineers push past it?"***

### Diagnostic Experiment A: Testing NVDEC Hardware Scaler (`-resize`) & Queue Depth (`-surfaces 16`)
To test whether `198 FPS` was bottlenecked by **VRAM write bandwidth** (writing full 4K NV12 frames) or **decoder surface starvation**, we ran `h264_cuvid` with 16 decode surfaces and its built-in hardware downscaler:

```bash
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda \
  -c:v h264_cuvid -surfaces 16 -resize 640x360 \
  -i data/4k_120fps_30s.mp4 -frames:v 500 -f null -
```

**Measured Output:**
```text
frame=  500 fps=198 q=-0.0 Lsize=N/A time=00:00:04.16 bitrate=N/A speed=1.65x
bench: utime=0.121s stime=0.059s rtime=2.519s
bench: maxrss=229316KiB
```

**What This Proves Scientifically:**
* Changing output resolution from `3840×2160` → `640×360` (a **36× reduction** in written pixels!) and expanding the surface queue to `16` produced the **exact same `198 FPS`** (`2.519s` vs `2.525s`).
* **Conclusion:** The bottleneck was **NOT** VRAM write bandwidth or queue depth. Because `-resize` executes *after* bitstream decoding, you proved the hard ceiling is the **H.264 bitstream entropy decoder (CABAC)** silicon clock limit inside your single Ampere NVDEC engine.
* *Note:* `-resize` is still valuable downstream when you want to reduce VRAM footprint, but to beat `198 FPS`, you must change the **input bitstream** or **decode architecture**.

---

### Diagnostic Experiment B: Switching Codec from H.264 → H.265 / HEVC (**2.23× Speedup Proven!**)
H.264 and H.265 (HEVC) are different video compression standards (analogous to `.zip` vs. modern `.zstd`). H.264's CABAC entropy coding is largely sequential on silicon, whereas **Ampere's 5th-gen NVDEC** has a much higher-throughput 4K hardware pipeline for **H.265 (HEVC)** (larger coding tree units, cleaner parallel decode paths, ~half the bitrate at equivalent quality).

**Step 1 — Re-encode 500 frames of our 4K clip to H.265 using the RTX 3050's hardware NVENC chip:**
```bash
ffmpeg -y -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid \
  -i data/4k_120fps_30s.mp4 -frames:v 500 -c:v hevc_nvenc -cq 24 /tmp/test_4k_hevc.mp4
```
* *Transcode output:* `frame=500 fps=100 q=18.0 Lsize=17654KiB bitrate=34918.8kbits/s speed=0.829x` (~5 seconds total one-time encode).

**Step 2 — Benchmark NVDEC decoding the 4K H.265 stream (`hevc_cuvid`):**
```bash
ffmpeg -benchmark -hwaccel cuda -hwaccel_output_format cuda \
  -c:v hevc_cuvid -i /tmp/test_4k_hevc.mp4 -f null -
```
* **Measured Output:**
  ```text
  frame=  500 fps=442 q=-0.0 Lsize=N/A time=00:00:04.16 bitrate=N/A speed=3.68x
  bench: utime=0.099s stime=0.033s rtime=1.131s
  bench: maxrss=228408KiB
  ```

**Why This Result Is Massive:**
1. **2.23× Faster on the Exact Same GPU:** NVDEC jumped from **`198 FPS` (`5.05 ms`) → `442 FPS` (`2.26 ms`)** simply by switching the input codec from H.264 to H.265!
2. **Beats 9 CPU Cores by +44%:** `442 FPS` (NVDEC HEVC) vs `307 FPS` (FFmpeg CPU burning 8.76 cores)—while using **144× less CPU time** (`0.099s` vs `14.259s`), **53% less RAM** (`228 MB` vs `484 MB`), and keeping every 4K frame in GPU VRAM with **0 ms** PCIe transfer.
3. **`speed = 3.68×` Real-Time 4K @ 120 FPS:** A single RTX 3050 Laptop GPU can decode **3.6 simultaneous 4K @ 120 FPS H.265 streams** while leaving >90% of CPU and 100% of Tensor Cores free!
4. **How You Do This in Production:** On real IP cameras (Hikvision, Dahua, Axis, Ubiquiti, Bosch), you simply switch the camera's stream profile dropdown from `H.264` → `H.265`.

---

### All 5 Real-World Production Tricks to Scale Past Single-Stream NVDEC Limits

1. **Codec Upgrade (H.264 → H.265 / AV1):**
   * Proven above: **2.23× higher 4K NVDEC FPS** (`198 → 442 FPS`) on the exact same silicon, plus lower network/RTSP bandwidth.
2. **Camera Dual-Stream (1080p / 720p Sub-Stream Architecture) — *#1 Industry Surveillance Trick*:**
   * Real IP cameras expose **two simultaneous RTSP endpoints** from the same optical sensor:
     ```text
     Camera Sensor ──┬──► Main Stream (rtsp://cam/stream1): 4K (3840×2160) ──► Saved to NVR/Disk (human playback/evidence)
                     └──► Sub-Stream  (rtsp://cam/stream2): 1080p or 720p  ──► NVDEC + TensorRT AI Engine
     ```
   * **The Math:** Since YOLO resizes every frame down to `640×640` anyway, decoding `1920×1080` processes **4× fewer pixels** than `3840×2160` (`2.07M` vs `8.29M` pixels).
   * **Impact:** NVDEC throughput jumps roughly **4×** (from `~198 FPS` 4K H.264 → **`~750–800+ FPS` 1080p H.264**, or **`~1,600+ FPS` 1080p H.265**), allowing a single 6 GB RTX 3050 to run **4–8+ live cameras simultaneously** (Phase 2).
3. **Skip Non-Reference Frames (`-skip_frame noref`) + Kalman Filter Interpolation (Phase 2):**
   * At 120 FPS (`8.33 ms` between frames), physical objects move only ~1–3 pixels per frame.
   * Skipping non-reference B-frames or running inference at stride `interval=1` (every 2nd frame = 60 FPS) while predicting intermediate bounding boxes with an **8-D Kalman Filter** doubles effective pipeline FPS with virtually zero tracking accuracy loss.
4. **Hybrid NVDEC + CPU Chunk Splitting *(Offline Batch Video Only)*:**
   * When analyzing a **recorded 1-hour 4K H.264 file** as fast as possible (not a live camera), NVDEC (`198 FPS`) leaves **97% of your CPU idle**, while CPU software decode can sustain `~300 FPS`.
   * Split the video file by timestamp across two parallel workers feeding the same `710 FPS` INT8 TensorRT engine:
     * **Worker 1 (NVDEC):** Decodes `00:00 → 25:00` at `~198 FPS`
     * **Worker 2 (CPU):** Decodes `25:00 → 60:00` at `~300 FPS`
     * **Combined throughput:** **`~500 FPS`**, finishing offline H.264 batch jobs **2.5× faster** than NVDEC alone.
5. **Multi-NVDEC Server GPUs (Hardware Scaling):**
   * Consumer/laptop GPUs (RTX 3050) have **1× NVDEC engine**.
   * Workstation/datacenter GPUs scale decode linearly: **RTX 4090 / A10** have **2× NVDEC** (~880 FPS 4K HEVC); **NVIDIA L4** has **4× NVDEC** (~1,600+ FPS 4K HEVC in a 72W slot!).

---

### End-to-End 4K @ 120 FPS Budget Comparison (`8.33 ms` Target)

| Pipeline Stage | Beginner (OpenCV CPU + TRT) | Pro H.264 (NVDEC + CUDA + TRT INT8) | **Pro H.265 (NVDEC HEVC + CUDA + TRT INT8)** |
| :--- | :--- | :--- | :--- |
| **4K Decode** | `8.30 ms` (CPU, ~7 cores) | `5.05 ms` (NVDEC H.264, 3% CPU) | **`2.26 ms`** (NVDEC HEVC, 9% of 1 core) |
| **4K Raw PCIe H2D Copy (`24.9 MB`)** | `~2.20 ms` (PCIe bottleneck) | `0.00 ms` (Already in GPU VRAM!) | **`0.00 ms`** (Already in GPU VRAM!) |
| **Fused CUDA Preprocess + INT8 TRT** | `~1.41 ms` (GPU) | `~1.41 ms` (Parallel w/ NVDEC!) | **`~1.41 ms`** (Parallel w/ NVDEC!) |
| **Effective Time per 4K Frame** | **`~11.9 ms`** (serial CPU+PCIe+GPU) | `max(5.05, 1.41) = ~5.05 ms` | **`max(2.26, 1.41) = ~2.26 ms`** |
| **Sustained 4K Throughput** | **~84 FPS ❌ (Drops frames, CPU 100%)** | **~198 FPS ✅ (1.65× real-time)** | **~442 FPS ✅ (3.68× real-time 4K @ 120 FPS!)** |

---

## 7. Cross-GPU & Cross-OS Systems Study: RTX 3050 (Native Linux / TRT 10.7) vs. RTX 4050 (WSL2 / TRT 11.4)

Running the exact same repository across two completely different laptops uncovered **four high-value systems engineering lessons** spanning GPU architecture, TensorRT 11 API breaking changes, WSL2 virtualization overhead, and C++ monotonic timers.

### 7.1 Measured Side-by-Side FP16 Comparison

| Metric | RTX 3050 6GB (`sm_86`, Native Debian 13, TRT 10.7) | **RTX 4050 6GB (`sm_89`, WSL2 Ubuntu 22.04, TRT 11.4)** | Systems Takeaway |
| :--- | :--- | :--- | :--- |
| **`trtexec` FP16 GPU Compute** | `1.74 ms` avg \| `1.81 ms` p99 \| **`572.4 FPS`** | **`0.92 ms` avg \| `1.15 ms` p99 \| `1,085.5 FPS`** | **Ada Lovelace (`sm_89`) GPU is 1.90× faster!** |
| **C++ Engine FP16 (1080p → 640)** | `1.90 ms` avg \| `2.12 ms` p99 \| **`526.3 FPS`** \| `83 MiB` | `3.72 ms` avg \| `6.60 ms` p99 \| `268.6 FPS` \| `92 MiB` | **WSL2 / WDDM Host→Device copy & sync tax** |
| **FP16 Engine File Size** | `9 MiB` | **`8 MiB`** (`6.05 MiB` FP16 weights) | True FP16 weights (`129` FP16 initializers) |
| **GPU Clock / Power Under Load** | Ampere `sm_86` | `2700 MHz` core / `8000 MHz` mem (`56.7 W`, `P0`) | Running at full boost clocks |

---

### 7.2 Why Is the 1.90× Faster RTX 4050 Slower in the C++ Loop on WSL2? (The WDDM Virtualization Tax)
At first glance, the numbers look contradictory:
* **Pure GPU compute (`trtexec`):** RTX 4050 (`0.92 ms`, `1,085.5 FPS`) crushes RTX 3050 (`1.74 ms`, `572.4 FPS`) by **1.90×**.
* **End-to-end 1080p C++ loop (`tensorrt_engine_runner`):** RTX 4050 on WSL2 (`3.72 ms`, `268.6 FPS`) is slower than RTX 3050 on bare-metal Debian Linux (`1.90 ms`, `526.3 FPS`).

**Root Cause:**
* On **bare-metal Linux (RTX 3050)**, `cudaMallocHost` pinned RAM transfers `6.22 MB` directly over physical PCIe DMA and overlaps cleanly with GPU compute (`~0.16 ms` net overhead above GPU compute).
* On **WSL2 (RTX 4050)**, CUDA runs through Windows' paravirtualized **WDDM driver (`/dev/dxg`)**. Every frame's `std::memset(6.22 MB)` + `cudaMemcpyAsync(H2D, 6.22 MB)` + `cudaStreamSynchronize()` crosses the Hyper-V/WDDM submission boundary, adding **`~2.8 ms` of host-to-GPU overhead**—more than **3× longer than the entire YOLOv8n neural network (`0.92 ms`)**!
* **Production Takeaway:** This proves empirically why **bare-metal Linux** (or **zero-copy NVDEC decoding directly in GPU VRAM** in Phase 2, eliminating Host→Device frame copies completely) is mandatory to unlock the RTX 4050's ~`1,000+ FPS` hardware potential.

---

### 7.3 TensorRT 10.7 → TensorRT 11.4 Strongly-Typed Migration (Single Repo, Both Laptops)
TensorRT 11.4 enforces **strongly typed networks only** and removed several legacy TRT 8/10 C++ APIs:
* Removed `NetworkDefinitionCreationFlag::kEXPLICIT_BATCH` → replaced by `createNetworkV2(0U)`.
* Removed `BuilderFlag::kFP16`, `BuilderFlag::kINT8`, `platformHasFastFp16()`, `platformHasFastInt8()`, and `IInt8EntropyCalibrator2` / `setInt8Calibrator()`.
* **How one codebase supports both laptops seamlessly:**
  1. **Compile-time version guards (`#if NV_TENSORRT_MAJOR < 11`)** in `trt_engine.hpp`, `trt_engine.cpp`, `trt_int8_calibrator.hpp`, and `main.cpp` keep full TRT 10 FP16/INT8 calibrator support on the RTX 3050 while compiling cleanly on TRT 11.4 on the RTX 4050.
  2. **Graph-level FP16 conversion (`scripts/onnx_convert_fp16.py`):** Converts `yolov8n_raw.onnx`'s backbone/neck/head weights & ops to FP16 (`129` FP16 initializers) with `keep_io_types=True`, then grafts Transpose → Slice → `cxcywh→x1y1x2y2` → `EfficientNMS_TRT` in FP32. Result: full FP16 Tensor Core speed, accurate FP32 box math, and **zero changes to C++ input/output buffers**.
  3. **Portable build system (`CMakeLists.txt` + `CMakePresets.json` + `scripts/build.sh`):** Auto-detects GPU compute capability (`sm_86` vs `sm_89`), prefers full system `/usr/local/cuda/bin/nvcc`, embeds TensorRT `RPATH`, and supports git-ignored `.env.local` / `CMakeUserPresets.json` for laptop-specific paths.

---

### 7.4 Benchmark Timer Forensics: Why `high_resolution_clock` Printed `-53.02 ms` on WSL2
On the first RTX 4050 WSL2 run, the benchmark printed:
```text
Avg: -53.02 ms | p50: 3.65 ms | ... | Throughput: -18.9 FPS
```
* **Root Cause:** On GCC's `libstdc++`, `std::chrono::high_resolution_clock` is aliased to `std::chrono::system_clock` (wall-clock time). Mid-benchmark, WSL2's Windows host time sync adjusted the wall clock backwards by ~11 seconds, causing `t1 - t0` to go negative on one frame and corrupt the mean.
* **Fix (`src/main.cpp`):** Replaced `std::chrono::high_resolution_clock` with **`std::chrono::steady_clock`**, which is strictly monotonic and guaranteed never to jump backwards.

---

### 7.5 CUDA Build Forensics on WSL2 (`cicc: not found` / `exit 127`)
* **Symptom:** CMake reported `The CUDA compiler identification is unknown` → `CUDA_ARCHITECTURES is empty for target "cmTC_9d23a"`.
* **Forensic Trail:** Opening `build/CMakeFiles/CMakeError.log` showed `nvcc` exited with `127` on `targets/x86_64-linux/nvvm/bin/cicc: not found`. The Conda `football` environment only contained partial runtime packages (`cuda-nvcc-tools`) rather than a full CUDA dev toolkit, while Ubuntu's `apt` CUDA was `11.5` (too old for `sm_89`).
* **Fix:** Purged Ubuntu CUDA 11.5, installed NVIDIA's official WSL-Ubuntu **`cuda-toolkit-12-8`** (toolkit only—never installing Linux GPU drivers inside WSL2), and configured `CMakeLists.txt` to prefer `/usr/local/cuda/bin/nvcc`.

---

## 8. Quick Systems & File Extension Cheat Sheet

| Term / File | Plain-English Meaning |
| :--- | :--- |
| **`.hpp` / `.cpp`** | C++ Header ("menu" / declarations) and C++ Source ("kitchen" / implementation), compiled by `g++`. |
| **`.cuh` / `.cu`** | CUDA Header (`__host__ __device__` structs + kernel declarations) and CUDA Source (`__global__` GPU kernels), compiled by `nvcc`. |
| **Pinned Memory (`cudaMallocHost`)** | Page-locked CPU RAM that the OS cannot move/swap, allowing single-copy direct PCIe DMA transfers to GPU VRAM. |
| **NVDEC (`h264_cuvid` / `hevc_cuvid` / `nvv4l2decoder`)** | Dedicated hardware video-decoding chip on NVIDIA GPUs that decodes H.264/HEVC/AV1 directly into GPU VRAM with near-0% CPU usage. |
| **H.265 / HEVC (`hevc_cuvid`)** | Newer video compression standard than H.264: ~half the bitrate at the same quality and **2.23× faster** 4K NVDEC decoding (`442 FPS` vs `198 FPS`) on RTX 3050. |
| **Dual-Stream (Sub-Stream)** | IP camera feature exposing a 4K Main Stream (for recording) and a 1080p/720p Sub-Stream (for AI), multiplying NVDEC camera capacity by ~4×. |
| **Grafting (`EfficientNMS_TRT`)** | Attaching NVIDIA's fused GPU NMS plugin node directly onto the end of an ONNX graph so post-processing runs on GPU in `<0.2 ms`. |
| **`p99` Latency** | 99th percentile latency—99% of frames finish faster than this value. Measures worst-case jitter/stutter. |
| **Amdahl's Law** | Speeding up only one part of a pipeline (e.g., INT8 TensorRT) yields diminishing returns once fixed overheads (PCIe copy, CPU `memset`) dominate. |
| **Phase 2 Next Step** | Connect real **NVDEC / DeepStream** zero-copy decoding to this TensorRT engine + add Multi-Camera MOT (8-D Kalman Filter in Eigen, BoT-SORT, OSNet Re-ID). |
