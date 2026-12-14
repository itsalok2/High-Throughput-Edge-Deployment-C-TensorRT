# Phase 1 Real-Task Testing, Calibration & End-to-End Verification Guide

This document defines the complete engineering protocol for moving beyond synthetic `std::memset` loops and isolated `ffmpeg` decode tests to **full end-to-end verification on real images and real video**—covering numerical parity, real-pixel INT8 calibration, active-NMS video throughput, and the Phase 1 capstone 4-way benchmark table.

---

## 1. Purpose & Gap Analysis: Why Synthetic Benchmarks Are Not Enough

In [phase1_benchmark_and_systems_deep_dive.md](./phase1_benchmark_and_systems_deep_dive.md) and [phase1_benchmark_commands_playbook.md](./phase1_benchmark_commands_playbook.md), we benchmarked the two halves of the system in isolation. That proved our hardware ceilings (`1.90 ms` FP16 / `1.41 ms` INT8 on RTX 3050; `0.92 ms` raw `trtexec` FP16 on RTX 4050; `442–519 FPS` 4K H.265 NVDEC decode), **but left three critical production gaps untested:**

| Untested Gap | Exact Location in Current Codebase | What Is Still Unproven |
| :--- | :--- | :--- |
| **1. Synthetic Zero-Object Inference Loop** | `src/main.cpp` (lines 99–124) | `std::memset(ptr, 120 + (i % 20), RAW_W * RAW_H * 3)` feeds flat gray pixels (`num_detections = 0` every frame). Color channel order (`BGR→RGB`), bilinear resize accuracy, inverse-affine un-letterboxing, and `EfficientNMS_TRT` latency under real overlapping detections are all untested. |
| **2. Disconnected NVDEC Decode** | `ffmpeg ... -f null -` CLI tests | NVDEC decoded 4K streams into VRAM and immediately discarded them (`-f null -`). Decoded frames have never been fed into `DoubleBufferedPipeline` to measure combined real-video throughput. |
| **3. Zero-Buffer INT8 Calibration** | `include/engine/trt_int8_calibrator.hpp` (lines 55–69) & `src/main.cpp` (line 67) | `src/main.cpp` passes `std::vector<std::string> dummy_imgs(100, "sample.jpg")`, and `getBatch()` copies the unpopulated zero-filled `host_batch_buffer_` to the GPU. INT8 speed (`710.6 FPS`) is real hardware output, **but `artifacts/calibration.cache` and `artifacts/yolov8n_int8.engine` have not been calibrated on real image pixels**. |

### The 3 Real-Task Testing Pillars (Mandatory Execution Order)

Run the pillars strictly in this order—**never trust speed or quantization numbers before correctness passes**:

1. **Pillar 1 — Correctness & Numerical Parity (`PyTorch FP32` vs. `C++ TensorRT FP16`):** Prove that every box coordinate, class ID, and confidence score matches Ultralytics `yolov8n.pt` within tight floating-point tolerances across both landscape and portrait aspect ratios.
2. **Pillar 2 — Real-Data INT8 Calibration & Quantization Accuracy Audit:** Populate `Int8EntropyCalibrator2` with diverse, properly letterboxed real frames, regenerate `artifacts/calibration.cache`, and verify INT8 recall/IoU retention against FP16.
3. **Pillar 3 — Real-Video End-to-End Benchmarking & Annotated Portfolio Proof:** Stream real 1080p/4K frames through decode + `DoubleBufferedPipeline`, record `Avg`/`p50`/`p95`/`p99` under active NMS load, complete the 4-way capstone table, and export an annotated `.mp4` demo.

---

## 2. Dataset Audit & How to Choose High-Quality Test Media

Selecting the wrong test video produces misleading accuracy failures that look like engine bugs.

### 2.1 Audit of Existing Media in This Repository

We inspected the media already present in `data/` and `scripts/`. **None of them are suitable as primary accuracy/parity test cases**, though two remain valuable as specialized stress tests:

| Existing File | Specs | Actual Visual Content | Verdict & Role |
| :--- | :--- | :--- | :--- |
| `scripts/frame_17.png` | `2320×1080` PNG | Dense indoor hall crowd (200+ overlapping people) | **NMS Stress Test Only.** Letterboxing `2320×1080 → 640×640` scales by `0.276×` (`640×298` active area). A `25–30 px` background person shrinks to `~7–8 px`—at/below YOLOv8n's `P3 = 8×8` minimum feature stride. Furthermore, 150+ overlapping boxes near `score_threshold = 0.25` / `iou_threshold = 0.45` cause non-deterministic FP32-vs-FP16 NMS tie-breaking. Keep **only** to test `max_output_boxes = 300` saturation. |
| `data/32471-392669575_60fps.mp4` | `1920×1080`, H.264, `59.94 FPS`, `2,682` frames | Single stationary rooster (`bird`, class `14`) | **1-Box Smoke Test Only.** Good to confirm basic video plumbing, but tests neither multi-object NMS nor multi-class/motion workloads. |
| `data/127181-738456794_30fps.mp4` | `3840×2160`, H.264, `30 FPS`, `1,490` frames | High-altitude aerial drone cityscape | **Decode Benchmark Only.** Highway cars are `~8–12 px` in 4K and shrink to **`~1.5–2 px`** at `640×640`. `yolov8n @ 640` physically cannot see them. |
| `data/4k_120fps_30s.mp4` | `3840×2160`, H.264, `120 FPS`, `3,600` frames | High-altitude aerial drone cityscape (`120 FPS`) | **4K @ 120 FPS NVDEC Benchmark Only.** Keep exclusively for measuring `h264_cuvid` vs. `hevc_cuvid` decode limits. |

### 2.2 Pixel-Budget Math & The "3-Second Selection Rule" for `640×640` YOLO

Before testing any image or video on a `640×640` single-stage detector, check the post-letterbox object size:

$$s = \min\left(\frac{640}{W_{\text{raw}}},\ \frac{640}{H_{\text{raw}}}\right), \qquad h_{\text{model}} = h_{\text{raw}} \times s$$

YOLOv8's finest detection head (`P3`) has stride `8`, meaning one grid cell covers an `8×8 px` patch on the `640×640` input. For reliable detection and stable IoU across FP32/FP16/INT8, targets should span at least **`20–24 px`** on the `640×640` canvas ($2.5\times\text{–}3\times$ the `P3` stride):

* **At `1080p` (`1920×1080`, $s = 0.333$):** Raw objects must be **$\ge 60\text{–}80\text{ px}$** tall/wide.
* **At `4K` (`3840×2160`, $s = 0.167$):** Raw objects must be **$\ge 120\text{–}160\text{ px}$** tall/wide.
* **Camera Height Rule:** Pick **eye-level (`2m`), storefront/warehouse CCTV (`3m–6m`), or highway pedestrian-overpass (`6m–12m`)** angles—never high-altitude (`>50m`) drone footage unless you are doing tiled SAHI inference or `1280×1280` training.

### 2.3 Recommended `data/test_suite/` Directory Layout & Sources

Organize a reusable test suite that validates **Phase 1 today** and carries directly into **Phase 2 (Weeks 5–8: BoT-SORT, Re-ID, Zone/Line Analytics)**:

```text
data/test_suite/
├── images/         # Tier 1: 4–6 clean parity unit-test images (landscape + portrait)
├── videos/         # Tier 2: 2–3 real surveillance/traffic 1080p/4K videos (15–30s)
└── calib_images/   # Tier 3: 300–500 diverse frames/images for INT8 KL-divergence PTQ
```

#### Tier 1 (`data/test_suite/images/`) — Parity Unit-Test Images
* **Criteria:** 5–15 distinct, non-piled-up objects (`80–400 px` at 1080p) across multiple COCO classes (`person`, `car`, `bus`, `truck`, `bicycle`, `dog`).
* **Must include BOTH aspect ratios** so `AffineMatrix` padding bugs cannot hide:
  * **Landscape (`W > H`, e.g., `1920×1080` or Ultralytics `zidane.jpg`):** Tests top/bottom gray bars (`oy > 0`, `ox = 0`).
  * **Portrait (`H > W`, e.g., `1080×1920` or Ultralytics `bus.jpg` `810×1080`):** Tests left/right gray bars (`ox > 0`, `oy = 0`)—immediately catches any `x`/`y` swap in `cuda_preprocess.cu` or `double_buffered_pipeline.hpp`.

#### Tier 2 (`data/test_suite/videos/`) — Real-Workload Video Clips
1. **Industry MOT Benchmark Sequences (`MOT17` Train Split, `1920×1080`, `30 FPS`):**
   * **`MOT17-09`** (eye-level pedestrian street, static camera, ~15–25 crisp people crossing paths)
   * **`MOT17-04`** (elevated CCTV view of a busy square)
   * **`MOT17-11` / `MOT17-13`** (moving street-level / bus-mounted camera—tests `person`, `car`, `bus` together)
   * *Why ideal:* Crisp uncompressed source frames with official ground-truth boxes, and you will reuse these exact sequences in **Phase 2 Step 11 (`TrackEval` HOTA/IDF1)**. *(License note: MOT17 is CC BY-NC-SA—use for engineering benchmarks/calibration, not commercial promotional reels.)*
2. **Commercial-Safe High-FPS Footage (Royalty-Free for Portfolio / Loom Demos):**
   * **Pexels / Pixabay `4K60` or `1080p60` Highway Overpass Traffic** (search `"highway bridge traffic 4k 60fps"` or `"freeway overpass cars 4k"`): Looking down 3–5 lanes of oncoming `car`, `truck`, `bus`, and `motorcycle` targets (`100–300 px`). Doubles as your Phase 2 directional line-counter clip.
   * **Pexels `4K60` / `1080p60` Street Crosswalk** (search `"pedestrian crosswalk street 4k 60fps"`): Elevated 3–5m angle with 10–25 separated pedestrians. Keep the native 4K file for NVDEC stress and transcode a `1080p` H.265 copy for Phase 2 multi-stream testing.
3. **Standard Edge Reference Streams:**
   * **NVIDIA DeepStream Samples** (`/opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4` & `sample_1080p_h265.mp4` inside the DeepStream container): Clean multi-class urban intersection (`person`, `car`, `bicycle`).
   * **Intel IoT DevKit Sample Videos** (`github.com/intel-iot-devkit/sample-videos`): `person-bicycle-car-detection.mp4`, `people-detection.mp4`, `store-aisle-detection.mp4`.

#### Tier 3 (`data/test_suite/calib_images/`) — INT8 Calibration Set (`300–500` Images)
* **Best mix:** **~300 random images from `COCO val2017`** (keeps all 80 COCO output heads well-calibrated so non-pedestrian classes don't collapse) **+ ~150 strided frames** sampled across 3–4 of your target street/traffic/indoor videos.
* **Sampling rule (critical):** Never dump 300 consecutive frames from a 5-second clip—consecutive frames are ~99% identical and bias the activation histogram toward one background. Sample at `1 FPS` (every 30th–60th frame):
  ```bash
  mkdir -p data/test_suite/calib_images
  ffmpeg -y -i data/test_suite/videos/traffic.mp4 -vf "fps=1" -q:v 2 data/test_suite/calib_images/traffic_%04d.jpg
  ffmpeg -y -i data/test_suite/videos/crosswalk.mp4 -vf "fps=1" -q:v 2 data/test_suite/calib_images/walk_%04d.jpg
  ```

---

## 3. Test 1 — Single-Image Numerical & Visual Parity (`PyTorch FP32` vs. `C++ TRT FP16`)

### 3.1 Objective & What Bugs It Catches

Before touching INT8 or multi-frame benchmarks, verify that your C++ pipeline (`DoubleBufferedPipeline` + `cuda_preprocess.cu` + `EfficientNMS_TRT`) produces the **exact same detections** as Ultralytics `yolov8n.pt`.

| Silent Pipeline Bug | Exact Symptom in Parity Check | Where to Fix |
| :--- | :--- | :--- |
| **`BGR ↔ RGB` swap** | Boxes are in the right place, but confidence drops `0.15–0.35` or classes flip (e.g., orange cone / red vehicle misclassified) | `src/preprocess/cuda_preprocess.cu` lines 39–45 (`p[0]=B, p[1]=G, p[2]=R`) |
| **Letterbox `ox` / `oy` or `scale` error** | Boxes match scale, but all detections shift vertically (landscape) or horizontally (portrait) | `include/preprocess/cuda_preprocess.cuh` (`compute_letterbox`) & `double_buffered_pipeline.hpp` lines 172–175 |
| **ONNX `Transpose` or `cxcywh → xyxy` bug** | Exploded, inverted (`x2 < x1`), or diagonal nonsense boxes | `scripts/onnx_surgery_step1_slice.py` / `onnx_surgery_step2_coords.py` |
| **Half-pixel bilinear center offset** | Consistent `1–3 px` shift across all boxes; IoU sits around `0.88–0.92` instead of `0.97+` | `cuda_preprocess.cu` lines 15–16 & 23–32 |
| **Missing `/ 255.0f` normalization** | `num_detections = 0` or garbage high-score boxes everywhere | `NormParams::scale` (`1.0f / 255.0f`) |

### 3.2 Pass / Fail Acceptance Criteria

Evaluate on Tier-1 images (`data/test_suite/images/`) for all ground-reference detections with `score >= 0.30` (leaving a `0.05` buffer above `score_threshold = 0.25` so boundary rounding does not skew pass/fail):

* **Class ID agreement:** **100%** on all matched objects (`score >= 0.30`).
* **Bounding-box overlap (IoU):** **$\ge 0.95$** mean and minimum IoU (well-aligned CUDA bilinear kernels typically achieve **`0.97 – 0.995`**).
* **Confidence delta ($|\text{score}_{\text{TRT\_FP16}} - \text{score}_{\text{PyTorch\_FP32}}|$):** **$\le 0.02$** per matched object.
* **Aspect-ratio coverage:** Must pass on **both** a Landscape image (`oy > 0`) and a Portrait image (`ox > 0`).

### 3.3 Implementation Workflow (Zero Extra C++ Dependencies Needed)

1. **Expose a single-frame raw BGR mode in `src/main.cpp`:**
   Add `--image-bgr <path.raw> --width <W> --height <H> --dump-json <out.json>`.
   * Read `W * H * 3` bytes directly into `pipeline.get_next_input_host_ptr()`, call `submit_frame_async()`, `collect_results()`, `flush_last()`, and write `[ { "x1": ..., "y1": ..., "x2": ..., "y2": ..., "score": ..., "class_id": ... }, ... ]` to `<out.json>`.
   * *(Reading raw `.bgr` avoids requiring `libopencv-dev` in `CMakeLists.txt` during Phase 1, while Python handles PNG/JPG decoding and side-by-side visualization.)*
2. **Write a parity verification script (`scripts/verify_parity.py`):**
   * Loads each image in `data/test_suite/images/` with `cv2.imread`, writes `/tmp/input.bgr`, and runs `./build/tensorrt_engine_runner --engine artifacts/yolov8n_efficient_nms.engine --image-bgr /tmp/input.bgr --width W --height H --dump-json /tmp/trt.json`.
   * Runs `YOLO("yolov8n.pt").predict(img, imgsz=640, conf=0.25, iou=0.45)` in Python on the exact same image.
   * Matches PyTorch vs. C++ boxes greedily by IoU within the same `class_id`, prints a per-box comparison table (`class | pt_score | trt_score | delta | IoU`), asserts the criteria in §3.2, and saves an overlay PNG (**Green = PyTorch FP32**, **Cyan = C++ TRT FP16**) to `artifacts/test_outputs/parity_<name>.png`.

---

## 4. Test 2 — Real-Data INT8 Calibration & Quantization Accuracy Audit

### 4.1 Fixing `Int8EntropyCalibrator2` (`include/engine/trt_int8_calibrator.hpp`)

In the current codebase:
* `src/main.cpp` line 67 passes `std::vector<std::string> dummy_imgs(100, "sample.jpg")`.
* `Int8EntropyCalibrator2::getBatch()` (`include/engine/trt_int8_calibrator.hpp` lines 55–69) copies `host_batch_buffer_` to `device_input_buffer_` without ever reading or preprocessing `image_paths_`.

#### The Preprocessing Symmetry Rule (Critical!)
TensorRT's `IInt8EntropyCalibrator2` measures layer-by-layer activation histograms to find optimal FP32-to-INT8 clipping thresholds $T$ via KL-divergence. **If calibration images are stretched or unnormalized differently than runtime inference, the activation scales will be wrong and mAP will collapse.**

To guarantee **100% bit-identical preprocessing** between calibration and runtime:
1. Pass the real list of 300–500 paths from `data/test_suite/calib_images/*.jpg` (e.g., via `--calib-dir data/test_suite/calib_images` in `src/main.cpp`).
2. Inside `getBatch()`:
   * Load the next `batch_size_` images (via `cv::imread` if OpenCV is linked, or an `ffmpeg` pipe / `stb_image.h` single-header loader for zero CMake bloat).
   * Copy each raw BGR image to a temporary device buffer `d_raw_calib_` and call **`preprocess::launch_fused_preprocess_kernel(...)`** from `src/preprocess/cuda_preprocess.cu` directly into `device_input_buffer_ + b * single_image_volume_`!
   * Calling the exact same CUDA kernel guarantees identical letterbox `114/255` padding, bilinear weights, `BGR→RGB` order, and `[0.0, 1.0]` scaling.
3. **Mandatory Cache Invalidation Before Re-Calibrating:**
   `readCalibrationCache()` (`trt_int8_calibrator.hpp` lines 71–84) loads `artifacts/calibration.cache` if it exists on disk. **Always delete the old zero-calibrated cache and old INT8 engine first:**
   ```bash
   rm -f artifacts/calibration.cache artifacts/yolov8n_int8.engine
   ```

### 4.2 Cross-GPU Note: TensorRT 10.7 (RTX 3050) vs. TensorRT 11.4+ (RTX 4050)

| Machine / SDK | How Real-Data INT8 Calibration Runs |
| :--- | :--- |
| **RTX 3050 (Debian 13, TensorRT 10.7)** | Uses the fixed C++ `IInt8EntropyCalibrator2`:<br>`./build/tensorrt_engine_runner --build --int8 --calib-dir data/test_suite/calib_images --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx --engine artifacts/yolov8n_int8.engine` |
| **RTX 4050 (TensorRT 11.4+)** | TRT 11 removed legacy `IInt8EntropyCalibrator2` (`src/engine/trt_engine.cpp` lines 71–75). Generate an explicitly quantized **Q/DQ strongly-typed ONNX** in Python (`nvidia-modelopt` or `onnxruntime.quantization.quantize_static` with QDQ format) fed by the exact same `data/test_suite/calib_images/` + preprocessing function, then build with `--build` (without `--int8`). |

### 4.3 Handling Box-Regression Sensitivity in YOLOv8 INT8

If Test 2 shows high classification recall (`>= 97%`) but box IoU drops below `0.90` (boxes slightly jittery or shifted by `5–10 px`), the usual culprit is **INT8 quantization of the final DFL / box-decode regression layers** (`bbox` coordinates require higher dynamic range than feature maps).
* **Fix (Phase 1 Week 3 Mixed-Precision Rule):** Use TensorRT's `kOBEY_PRECISION_CONSTRAINTS` / per-layer `setPrecision(nvinfer1::DataType::kHALF)` on the final `Concat` / box-decode nodes ahead of `EfficientNMS_TRT` (keep `EfficientNMS_TRT` in FP32) so only the backbone/neck runs in INT8 while box coordinates stay in FP16/FP32.

### 4.4 INT8 Accuracy Audit Acceptance Criteria

Run `scripts/verify_parity.py` (or a batch evaluation script) comparing **C++ TRT INT8** against **C++ TRT FP16** across **100+ held-out frames** (frames *not* in `calib_images/`):

| Metric (INT8 vs. FP16) | Target Threshold | Meaning if Failed |
| :--- | :--- | :--- |
| **Object Recall Retention** | **$\ge 97\%$** of FP16 detections (`score >= 0.30`) matched | Calibration set lacked diversity or `calibration.cache` was stale |
| **Spurious False Positives** | **$\le 2\%$** extra unmatched boxes | INT8 clipping threshold $T$ too tight; verify `114/255` letterbox symmetry |
| **Mean Matched Box IoU** | **$\ge 0.92$** | Quantization noise in final DFL/box-coord layers → force head layers to FP16 |
| **Mean $|\Delta \text{score}|$** | **$\le 0.05$** | Normal INT8 quantization noise band |
| **Sustained `1080p → 640` Throughput** | **`~680–720+ FPS`** on RTX 3050 | Confirms real-box NMS adds minimal overhead over the `710.6 FPS` synthetic run |

---

## 5. Test 3 — End-to-End Real Video Pipeline (`NVDEC → C++ DoubleBufferedPipeline → Annotated MP4`)

### 5.1 Zero-Bloat Ingestion Architecture (Works Immediately on Debian 13)

`ffmpeg 7.1` with `h264_cuvid` / `hevc_cuvid` is already installed on this machine, whereas `libopencv-dev` is not yet installed. You can stream real hardware-decoded frames directly into `DoubleBufferedPipeline` from `src/main.cpp` using a `popen()` raw-video pipe—no new CMake libraries required:

```text
[MP4 / RTSP] ──► ffmpeg (-hwaccel cuda -c:v h264_cuvid) ──► raw bgr24 pipe (1920×1080×3)
                                                                       │
                                                                 fread() into
                                                        pipeline.get_next_input_host_ptr()
                                                                       │
                                                       [DoubleBufferedPipeline]
                                                H2D DMA → CUDA Preprocess → TRT + NMS → D2H
                                                                       │
                                                  JSONL Detections + Annotated MP4
```

* **Decode input command spawned by `--video`:**
  ```bash
  ffmpeg -loglevel error -hwaccel cuda -c:v h264_cuvid -i <input.mp4> -f rawvideo -pix_fmt bgr24 -
  ```
  *(Note: For HEVC inputs, switch `-c:v h264_cuvid` to `-c:v hevc_cuvid`, or omit `-c:v` to let `ffmpeg` auto-select `cuvid`/decode. Once `libopencv-dev` is installed for Phase 2, `cv::VideoCapture` can optionally replace `popen` for local file reads, and DeepStream `NVMM` in Phase 2 Week 5 will eliminate the `bgr24` CPU pipe completely.)*

### 5.2 Measure Two Distinct Timers (Do Not Mix Them!)

When `--video` runs on a 500+ frame real clip (`data/test_suite/videos/traffic.mp4` or `MOT17-09`), log **two separate clocks** using `std::chrono::steady_clock`:

1. **Timer A — Core C++ Engine Latency (`get_next_input_host_ptr` → `submit_frame_async` → `collect_results`):**
   * Isolates `H2D DMA + Fused CUDA Preprocess + TensorRT + Active EfficientNMS_TRT (sorting 15–40 real boxes) + D2H + Un-letterbox`.
   * **Expected finding:** Nearly identical to the synthetic numbers (`~1.4–1.6 ms` INT8 / `~1.9–2.1 ms` FP16 on RTX 3050), proving active NMS adds `< 0.1–0.2 ms` under normal scene density.
   * Also test `scripts/frame_17.png` repeated 200 times to measure **worst-case 300-box NMS saturation**.
2. **Timer B — Total Wall-Clock End-to-End Throughput (Decode + Pipe `fread` + Pipeline):**
   * Includes `ffmpeg` NVDEC decode + CUDA `NV12→BGR24` download over PCIe + OS pipe `fread(6.22 MB)`.
   * **Why Timer B matters for Phase 2:** Watching Timer B drop to `~150–250 FPS` because of the `6.22 MB` CPU pipe empirically proves why **Phase 2 moves decoding into DeepStream `NVMM` GPU memory (zero-copy VRAM-to-VRAM)**.

### 5.3 Generating the Annotated Portfolio `.mp4`

Dump per-frame detections from `--video` to `artifacts/test_outputs/dets.jsonl` (`{"frame": i, "latency_ms": ..., "boxes": [...]}`), then render the annotated video (bounding boxes, COCO class label, confidence, object count, and rolling `FPS` / `ms` HUD) via a short Python OpenCV/FFmpeg overlay script into `artifacts/test_outputs/phase1_annotated_demo.mp4` (encoded with `libx264` or `hevc_nvenc`). Visually scrub through 10–20 seconds of output to confirm zero flickering, tight boxes around moving vehicles/pedestrians, and accurate labels.

---

## 6. Test 4 — Phase 1 Capstone 4-Way Head-to-Head Benchmark Table

The Phase 1 curriculum deliverable requires a reproducible comparison table proving your C++20 TensorRT engine outperforms standard Python deployments on **identical real frames and identical hardware**.

### 6.1 Fair-Comparison Protocol (Mandatory Controls)

Every candidate below **must** run under identical conditions:
* **Input clip:** Same 500 frames of a real `1920×1080` video (`data/test_suite/videos/traffic_1080p60.mp4`, ~10–25 objects/frame).
* **Warmup:** 20 frames discarded before timing (`cudaDeviceSynchronize` / steady-state GPU clocks).
* **Model & thresholds:** Exact same `yolov8n` weights, `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`.
* **Timing scope:** Pre-decoded frames (pinned or CPU array already in memory, excluding disk/MP4 decode jitter) → **Preprocess + H2D + Inference + NMS + D2H/Postprocess → final `1920×1080` box list**.
* **VRAM measurement:** Record peak GPU memory delta via `nvidia-smi --query-compute-apps=pid,used_memory --format=csv -l 1` during a sustained loop.

### 6.2 Phase 1 Real-Task Results Table (Template to Fill)

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Python PyTorch (`ultralytics`)** | FP32 | `1080p → 640` | *(fill)* | *(fill)* | *(fill)* | *(fill)* | `1.00×` | *(fill)* | `1.000` (ref) |
| **2. Python ONNX Runtime (`CUDAExecutionProvider`)** | FP32 / FP16 | `1080p → 640` | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | FP16 | `1080p → 640` | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(target ≥ 0.95)* |
| **4. C++20 TensorRT (Real-Calibrated)** | INT8 | `1080p → 640` | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(fill)* | *(target ≥ 0.92)* |

*(Add a companion 2-row note underneath for **End-to-End Real Video + NVDEC Pipe** FPS and **Dense-Crowd `frame_17.png` 300-Box NMS Stress** latency.)*

---

## 7. Execution Runbook Checklist & Troubleshooting Matrix

### 7.1 Ordered Runbook Checklist

- [ ] **Step 1 — Assemble `data/test_suite/`:** Place 4–6 clean images (including at least 1 Landscape + 1 Portrait) in `images/`, 1–2 real `1080p`/`4K` street or highway videos in `videos/`, and 300–500 diverse frames (`fps=1` across multiple scenes + COCO `val2017` subset) in `calib_images/`.
- [ ] **Step 2 — Add `--image-bgr`, `--calib-dir`, and `--video` flags to `src/main.cpp`** and implement real image loading + `launch_fused_preprocess_kernel` inside `include/engine/trt_int8_calibrator.hpp`. Rebuild with `./scripts/build.sh`.
- [ ] **Step 3 — Run Test 1 (Parity):** Execute `scripts/verify_parity.py` against `yolov8n.pt` on `images/` (plus `frame_17.png` as stress). Verify 100% class match, IoU $\ge 0.95$, $|\Delta \text{score}| \le 0.02$, and inspect `parity_*.png`.
- [ ] **Step 4 — Run Test 2 (Real INT8 Calibration):** `rm -f artifacts/calibration.cache artifacts/yolov8n_int8.engine`, rebuild `--build --int8 --calib-dir data/test_suite/calib_images`, then run the held-out accuracy audit ($\ge 97\%$ recall, $\ge 0.92$ IoU).
- [ ] **Step 5 — Run Test 3 (Real Video Pipeline):** Execute `--video` on your `1080p` street/traffic clip, record both Engine (`Timer A`) and Full-Pipe (`Timer B`) latencies, and generate `phase1_annotated_demo.mp4`.
- [ ] **Step 6 — Run Test 4 (Capstone 4-Way Benchmark):** Run all 4 runtimes over the exact same 500 real frames, fill §6.2, and promote the table + annotated demo GIF/clip into the repository `README.md`.

### 7.2 Failure Modes & Troubleshooting Matrix

| Symptom Observed | Most Likely Root Cause | Exact Fix |
| :--- | :--- | :--- |
| **INT8 mAP collapses or detects garbage after updating `calib_images/`** | `readCalibrationCache()` loaded the old zero-calibrated `artifacts/calibration.cache` | Run `rm -f artifacts/calibration.cache artifacts/yolov8n_int8.engine` and rebuild |
| **INT8 detections match class, but boxes jitter / IoU `< 0.90`** | Final YOLOv8 DFL/box-decode layers clipped under INT8 | Force final box-regression head layers to FP16 (`kHALF`) while keeping backbone/neck INT8 |
| **Parity boxes shifted vertically (landscape) or horizontally (portrait)** | Wrong `ox`/`oy` offset or `v[2]`/`v[5]` sign in `AffineMatrix` or un-letterbox | Inspect `include/preprocess/cuda_preprocess.cuh` lines 16–24 vs. `double_buffered_pipeline.hpp` lines 172–175 |
| **C++ scores noticeably lower on red/blue objects than PyTorch** | `BGR ↔ RGB` channel index flipped in `cuda_preprocess.cu` | Verify `p00[0]` = B, `p00[1]` = G, `p00[2]` = R writes to `dst_chw[2]` (B), `[1]` (G), `[0]` (R) |
| **Almost `0` detections on aerial/wide-angle video** | Raw objects `< 60 px` at 1080p (`< 120 px` at 4K) shrink below `P3 = 8×8` stride at `640×640` | Switch to eye-level / 2nd-floor CCTV / highway-bridge test footage (§2.2) |
| **`TensorRT` engine load fails after pulling repo on another laptop** | `.engine` plan files are GPU SM-arch (`sm_86` vs. `sm_89`) and TRT-version specific | Rebuild `.engine` natively on the target GPU (`--build`); never commit `.engine` files |
| **Negative or erratic latency on WSL2** | Using `system_clock`/`high_resolution_clock` (affected by host time sync) or WDDM H2D tax | Keep `std::chrono::steady_clock` (`src/main.cpp` line 114) and run final `p99` SLAs on bare-metal Linux |
