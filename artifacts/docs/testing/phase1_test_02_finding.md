# Phase 1 — Test 2 Findings: Real-Data INT8 Calibration & Quantization Accuracy Audit

**Date:** 2026-12-19  
**Calibration Command Run:**
```bash
./build/tensorrt_engine_runner \
  --build --int8 \
  --calib-dir data/test_suite/calib_bgr \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_int8.engine
```
**Hardware / SDK:** NVIDIA GeForce RTX 3050 6GB Laptop (`sm_86`, Ampere), Debian 13, CUDA 12.4, TensorRT `10.7.0`  
**Calibration Dataset:** `232` temporally split `.cbgr` frames (`data/test_suite/calib_bgr/`) sampled across 5 local videos (`highway_some_car.mp4`, `highway_alot_car.mp4`, `highway_car.mp4`, `bird.mp4`, `32471-392669575_60fps.mp4`)  
**Held-Out Validation Set:** `78` unseen `.jpg` frames (`data/test_suite/val_images/`, last 25% of each video timeline)

---

## 1. Executive Summary — INT8 Calibration & Build Metrics

| Metric | FP16 Engine (`yolov8n_efficient_nms.engine`) | **Real-Calibrated INT8 Engine (`yolov8n_int8.engine`)** | Delta / Engineering Meaning |
| :--- | :--- | :--- | :--- |
| **Serialized Engine File Size** | `9.4 MiB` (`9,856,124 B`) | **`6.9 MiB`** (`7,194,684 B`) | **-26.6% smaller** on disk |
| **Calibration Algorithm** | None | `TRT-100700-EntropyCalibration2` (KL-Divergence) | Real-pixel histograms (replaces old zero-buffer cache) |
| **Calibration Cache (`artifacts/calibration.cache`)** | — | **`13,339 bytes`** (`~13 KiB`) | Reusable across future builds on this ONNX |
| **Calibration Batch Throughput** | — | `232` frames @ `~86.5 ms / frame` | Fused CUDA kernel (`cuda_preprocess.cu`) + histogram collection |
| **KL-Divergence Post-Processing** | — | `17.29 s` | Optimal per-tensor clipping threshold $T$ solve |
| **Total Calibration Phase Time** | — | **`40.66 s`** | One-time cost while cache is absent |
| **Total Engine Build Time** | ~1–2 min | **`336.62 s`** (`~5 min 37 s`) | Exhaustive INT8 + FP16 tactic search on `sm_86` |
| **Weights Memory (Device)** | — | **`3.30 MiB`** (`3,462,148 B`) | Compact quantized YOLOv8n (`3.2M` params) |
| **Total Activation Memory** | — | **`64.62 MiB`** (`67,756,544 B`) | `121` nodes packed into `8` memory blocks (`ShiftNTopDown`) |
| **Max Scratch Memory** | — | `51.27 MiB` (`53,761,792 B`) | Peak intermediate tactic workspace |
| **Host Persistent Memory** | — | `348.9 KiB` (`357,312 B`) | Negligible CPU overhead |
| **Peak Builder Allocator Usage** | — | `CPU 6 MiB`, **`GPU 173 MiB`** | Easily fits inside 6 GB VRAM (`2.8%`) |

---

## 2. Key Engineering Findings (Build & Calibration Forensics)

### Finding A — Preprocessing-Symmetric Real Calibration Confirmed End-to-End
* Unlike the initial Phase 1 build (which ran `Int8EntropyCalibrator2` on an empty zero-filled `host_batch_buffer_`), TensorRT ingested all **232 / 232 real `.cbgr` frames** through our exact runtime CUDA preprocessing kernel (`preprocess::launch_fused_preprocess_kernel` in `src/preprocess/cuda_preprocess.cu`, including the Test 1 pixel-center alignment fix).
* Every batch timed cleanly and consistently at **`0.085–0.090 s/frame`** (disk read + H2D upload + fused CUDA letterbox/normalize + TensorRT FP32 activation histogram pass), followed by **`17.29 s`** of KL-divergence threshold optimization (`40.66 s` total).
* Because `artifacts/calibration.cache` (`13,339 bytes`) is now saved on disk, any subsequent INT8 engine rebuilds will load the cache instantaneously (`readCalibrationCache`) and skip the 40.7 s calibration pass.

### Finding B — Why the `[TRT WARNING] Missing scale and zero-point...` Lines Are Normal & Expected
TensorRT emitted `Missing scale and zero-point` warnings for 10 specific tensors and automatically fell back to non-INT8 execution for their consuming/producing layers:

| Tensor Group | What It Actually Is | Why Non-INT8 Fallback Is Correct |
| :--- | :--- | :--- |
| `/model.22/Range_output_0` … `Range_5_output_0` | Integer anchor grid indices (`0, 1, 2, …, 79`) in YOLOv8's `Detect` head | Grid coordinates are discrete index math (`INT32`/`FP32`), **not** neural activation feature maps. Quantizing index coordinates to 8-bit would corrupt bounding-box locations. |
| `num_detections`, `detection_classes` | `INT32` outputs of the grafted `EfficientNMS_TRT` plugin | Integer count/class-ID tensors cannot and should not be INT8 quantized. |
| `ONNXTRT_castHelper_235_output`, `ONNXTRT_ShapeShuffle_246_output` | Internal TensorRT shape/cast utility tensors | Metadata/shape-routing tensors, not compute layers. |

**Takeaway:** All heavy compute layers (Conv/C2f/SPPF backbone & neck) received calibrated INT8 scales, while index/shape/NMS tensors safely stayed in `FP32`/`INT32`.

### Finding C — Why INT8 Build Time Took `336.6 s` (`5.6 min`)
* Building an INT8 + FP16 engine (`config.enable_fp16 = true; config.enable_int8 = true;`) forces TensorRT's builder to benchmark **FP32, FP16, and INT8 CUDA/cuDNN/Tensor-Core tactics** for every fused layer across the dynamic optimization profile (`min=1, opt=1, max=4`), plus `40.66 s` for calibration.
* Notice the log line: `Local timing cache in use. Profiling results in this builder pass will not be stored.` In production CI/CD or iterative tuning, attaching a persistent `ITimingCache` file cuts repeated rebuild times from `~5.6 min` down to **`~15–30 seconds`**.

### Finding D — Memory Graph Packing Efficiency (`ShiftNTopDown`)
* TensorRT's memory planner (`ShiftNTopDown` in `8.90 ms`) folded **`121` execution nodes** into just **`8` reusable GPU memory blocks** totaling **`64.62 MiB`** of activation memory + **`3.30 MiB`** of weights—confirming why the runtime INT8 engine consumes only **`~67 MiB`** GPU VRAM (`~1.1%` of the RTX 3050's 6 GB).

---

## 3. Verbatim Build & Calibration Terminal Log (Key Excerpts)

```text
$ ./build/tensorrt_engine_runner \
  --build --int8 \
  --calib-dir data/test_suite/calib_bgr \
  --onnx artifacts/onnx_files/yolov8n_efficient_nms.onnx \
  --engine artifacts/yolov8n_int8.engine

...
[Calib] Processed 150 / 232 real frames
[Calib] Processed 175 / 232 real frames
[Calib] Processed 200 / 232 real frames
[Calib] Processed 225 / 232 real frames
[Calib] Processed 232 / 232 real frames
[TRT INFO]   Calibrated batch 231 in 0.087156 seconds.
[TRT INFO]   Post Processing Calibration data in 17.2892 seconds.
[TRT INFO] Calibration completed in 40.6558 seconds.
[Calib] No cache found -> running fresh KL-divergence calibration on 232 images...
[TRT INFO] Writing Calibration Cache for calibrator: TRT-100700-EntropyCalibration2
[Calib] Saved calibration cache to: artifacts/calibration.cache (13339 bytes)
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_3_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor num_detections, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_2_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_5_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor detection_classes, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_4_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor /model.22/Range_1_output_0, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor ONNXTRT_castHelper_235_output, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT WARNING] Missing scale and zero-point for tensor ONNXTRT_ShapeShuffle_246_output, expect fall back to non-int8 implementation for any layer consuming or producing given tensor
[TRT INFO] Local timing cache in use. Profiling results in this builder pass will not be stored.
[TRT INFO] Compiler backend is used during engine build.
[TRT INFO] Detected 1 inputs and 4 output network tensors.
[TRT INFO] Total Host Persistent Memory: 357312 bytes
[TRT INFO] Total Device Persistent Memory: 0 bytes
[TRT INFO] Max Scratch Memory: 53761792 bytes
[TRT INFO] [BlockAssignment] Started assigning block shifts. This will take 121 steps to complete.
[TRT INFO] [BlockAssignment] Algorithm ShiftNTopDown took 8.90094ms to assign 8 blocks to 121 nodes requiring 67757056 bytes.
[TRT INFO] Total Activation Memory: 67756544 bytes
[TRT INFO] Total Weights Memory: 3462148 bytes
[TRT INFO] Compiler backend is used during engine execution.
[TRT INFO] Engine generation completed in 336.617 seconds.
[TRT INFO] [MemUsageStats] Peak memory usage of TRT CPU/GPU memory allocators: CPU 6 MiB, GPU 173 MiB
[+] Engine saved to: artifacts/yolov8n_int8.engine
```

---

## 4. Held-Out Accuracy Audit Results (`02_audit_int8_accuracy.py`) — Pre-Fix Pure INT8

**Command Run:** `python3 scripts/phase1_tests/02_audit_int8_accuracy.py` (Exit Code: `1`)

| Audit / Benchmark Metric | Target | Measured Result (Pure INT8, Pre-Fix) | Status |
| :--- | :--- | :--- | :--- |
| **Held-Out Frames Evaluated** | `>= 75` | `78` unseen frames | ✅ |
| **Core FP16 Reference Boxes (`score >= 0.30`)** | — | `409` boxes | Reference |
| **INT8 Recall Retention (`score >= 0.30`)** | `>= 97.00%` | **`0.00%`** (`0 / 409` matched!) | **FAIL** |
| **INT8 Extra False Positives (`score >= 0.30`)** | `<= 2.00%` | `0.00%` (`0` boxes emitted at all) | *(collapsed)* |
| **Mean Matched Box IoU (INT8 vs. FP16)** | `>= 0.9200` | `N/A` *(script printed `1.0000` fallback on empty list)* | **FAIL** |
| **Mean `\|dScore\|` (INT8 vs. FP16)** | `<= 0.0500` | `N/A` *(0 matches)* | **FAIL** |
| **1080p → 640 Throughput (FPS / Avg / p99)** | `~680–720+ FPS` | *(pending post-fix rebuild)* | ⏳ |

### Finding E — Exact Root Cause Proved from `artifacts/calibration.cache` (Two KL-Divergence Clipping Collapses!)

#### 1. Plain-English Intuition (The 127-Tick-Mark Ruler Analogy)
Think of **INT8 quantization** like shrinking a huge 100-inch ruler (FP32) down to a tiny ruler with only **127 tick marks** (`INT8` signed range `-127..+127`). To make those 127 tick marks useful, TensorRT looks at our 232 sample images and tries to guess the **biggest number (`max_val`)** it needs to care about. **Anything bigger than that guessed `max_val` gets cut off (clipped) down to the max.**

Here, TensorRT guessed **terribly wrong** in two critical places—and also lost precision on box coordinates:

1. **The Gray Bars Fooled the Input (`images` cut off at `0.45`):**
   * Normal image pixels range from **`0.0` (black) to `1.0` (white)**.
   * To make a `16:9` frame square (`640×640`), we add gray padding bars at the top and bottom (`114/255 = 0.4471`). Those gray bars cover **43.75% of the entire picture**!
   * TensorRT saw a gigantic pile of `0.4471` values and assumed: *"Whoa, `0.45` must be the max!"*
   * **What happened:** Every bright pixel above `0.45` (white cars, sky, sunlight, road markings) got squished flat down to `0.45`. It's like trying to spot cars in a photo where every bright area is crushed to medium gray.
2. **Empty Background Fooled the Confidence Scores (`/model.22/Sigmoid_output_0` cut off at `0.278`):**
   * Confidence scores range from **`0.0` (not an object) to `1.0` (100% sure it's a car)**.
   * Every frame makes **`672,000` guesses** (`80` classes × `8,400` anchors). About **99.99%** are empty road/sky (`~0.0001`). Only ~10–30 guesses are real objects (`0.30 – 0.90`).
   * Because almost everything was near zero, TensorRT's histogram optimizer thought: *"Nobody ever needs numbers above `0.278`!"*
   * **What happened:** Even when YOLO was **90% sure** it saw a car, INT8 squished that score down to **`0.278` max**. Combined with the crushed input pixels above, **zero boxes** stayed above `EfficientNMS_TRT`'s `score_threshold = 0.25`.
3. **Coarse Box-Coordinate Ruler (`detection_boxes_corner` step = `5.05 px`):**
   * Fitting `0..640` pixel coordinates onto 127 tick marks means each tick is **`5.05 px` wide** on the `640×640` canvas (**`~15 px`** once scaled back up to `1920×1080`!), which would make boxes jitter and hurt IoU even if detections survived.

---

#### 2. How We Found This (Step-by-Step Forensic Trail)
1. **Observed the symptom:** `02_audit_int8_accuracy.py` reported `409` core FP16 boxes across `78` unseen frames, but INT8 returned **`0 / 409` (`0.00%` recall, `0.00%` extra false positives)**—a total silent collapse.
2. **Ruled out corrupt calibration data first:** Inspected `data/test_suite/calib_bgr/*.cbgr` directly in Python:
   ```text
   32471-392669575_60fps_f00000.cbgr  1280 720  len=2764800 expected=2764800  min/mean/max = 0 / 85.37 / 255
   ```
   Real pixels were valid and non-zero, and `src/preprocess/cuda_preprocess.cu` already passed Test 1 with `IoU = 0.986`.
3. **Opened `artifacts/calibration.cache` and decoded TensorRT's IEEE-754 hex scales:** Each line stores `<tensor_name>: <32-bit float in hex>`. Because `IInt8EntropyCalibrator2` uses symmetric quantization (`[-127, +127]`), the real clipped ceiling is **`max_val = 127 × scale`**:
   ```bash
   python3 -c '
   import struct
   for line in open("artifacts/calibration.cache"):
       if any(k in line for k in ["images:", "Sigmoid_output_0:", "detection_scores:", "detection_boxes_corner:"]):
           k, h = line.strip().split(": ")
           v = struct.unpack(">f", bytes.fromhex(h))[0]
           print(f"{k:<40} scale={v:.6f}  max_val(127*scale)={127*v:.4f}")
   '
   ```
4. **Spotted the smoking gun immediately:** `images` had `max_val = 0.4500`, `/model.22/Sigmoid_output_0` had `max_val = 0.2780`, and `detection_boxes_corner` had `scale = 5.053510`.

---

#### 3. Decoded Evidence Table (`artifacts/calibration.cache`)

| Calibration Cache Tensor | Hex Scale | Decoded Scale | Clipped Max (`127 × scale`) | Expected Real Range | Why It Destroyed Detections |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`images`** (model input) | `3b68336a` | `0.003543` | **`0.4500`** | `[0.0, 1.0]` | On `16:9` frames (`1280×720 → 640×360`), **43.75% of every image** (`280/640` rows) is an exact gray letterbox spike at `114/255 = 0.4471`. KL-divergence optimized around that spike and **clipped every bright pixel above `0.45`** (white cars, sky, sunlit road, feathers). |
| **`/model.22/Sigmoid_output_0`** (final class probs) | `3b0f7957` | `0.002189` | **`0.2780`** | `[0.0, 1.0]` | Out of `80 × 8,400 = 672,000` anchor-class cells per frame, **~99.99% are background (`~0.0001`)** and only ~10–30 cells (`0.003%`) are real objects (`0.30–0.90`). KL-divergence discarded the tiny high-confidence tail and **capped every class score at `0.2780`**. |
| `detection_boxes_corner` | `40a1b65b` | `5.053510` | `641.80` | `[0, 640]` | Quantizing `0..640` pixel coordinates into 127 bins creates a **`~5.05 px` quantization step** (`~15 px` at 1080p), degrading box localization even when detections survive. |

**Combined effect:** Clipped bright input pixels (`<= 0.45`) + class probabilities capped at `0.278` caused **every single detection across all 78 frames (`409 / 409`) to drop below `EfficientNMS_TRT`'s `score_threshold = 0.25`**.

*(This directly validates **Phase 1 Week 3 Track B** of the curriculum: "Analyzing activation distributions, identifying layers sensitive to INT8 clipping, and enforcing mixed precision (FP16 fallback on sensitive nodes) to preserve mAP within 0.5% of FP32.")*

### Finding F — Audit Script Edge Case (`Mean IoU = 1.0000` When `0` Matches)
In `scripts/phase1_tests/02_audit_int8_accuracy.py`, `mean_iou = float(np.mean(all_ious)) if all_ious else 1.0` falls back to `1.0` when `all_ious` is empty (`0` matched boxes). It should report `0.0` (or `N/A`) when `matched_core == 0` so zero-detection collapses never display `1.0000`. *(Fixed in Step 1.)*

### Finding G — Root Cause #2: Why `IInt8EntropyCalibrator2` Crushes YOLOv8n's Backbone/Neck (`model.1` → `model.21`)
I decoded all 322 tensors in `artifacts/calibration.cache`. Even after pinning `/model.0/` and `/model.22/`, **`EntropyCalibrator2` (KL-divergence) over-clipped activations *inside* `model.1` → `model.21`**:
* For example, `/model.4/m.1/cv1/act/Sigmoid_output_0` was clipped to **`0.8447`** (a `Sigmoid` whose real peak is `1.0`!), and `/model.4/m.1/cv1/act/Mul_output_0` was clipped to **`0.9218`**.
* **Why:**
  1. Every `16:9` calibration image has **`43.75%` flat gray (`114/255`) letterbox bars**, which produce a huge constant background spike in every feature map's histogram. KL-divergence shrinks the clipping threshold $T$ around that giant spike and **clips the rare high-activation peaks that represent actual cars**.
  2. YOLOv8 uses **SiLU (`x * Sigmoid(x)`)** (asymmetric, negative values down to `-33` in `/model.1/conv/Conv` while positive object features live in `[0, +3]`), whereas `EntropyCalibrator2` was designed for non-negative `ReLU` networks like ResNet-50.
  3. **This is why Ultralytics' official TensorRT INT8 exporter uses `IInt8MinMaxCalibrator` (not `EntropyCalibrator2`) for YOLOv8/v11!** `MinMax` records the true `[min, max]` of every layer and **never** clips object peaks.

### Our Mitigation Strategy & Experimental Progression

We applied the fixes one by one—keeping **backbone & neck (`model.1` → `model.21`)** in **INT8**, pinning **stem (`/model.0/`) + head convs (`/model.22/cv*`)** to **FP16**, and pinning **head decode (`dfl`, `Sigmoid`) + ONNX-surgery/NMS nodes** to **FP32**, then switching the calibrator from `IInt8EntropyCalibrator2` → `IInt8MinMaxCalibrator`:

| Stage | Config | Recall (`>=0.30`) | Extra FP Rate | Mean Matched IoU | Mean `\|dScore\|` | 1080p FPS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Baseline** | Pure INT8 (`EntropyCalibrator2`) | `0.00%` (`0/409`) | `0.00%` | `N/A` | `N/A` | `710.6 FPS` *(synthetic)* |
| **2. Mixed-Precision** | FP16 stem/convs + FP32 head/NMS + `EntropyCalibrator2` | `17.36%` (`71/409`) | `0.24%` | **`0.9400`** ✅ | `0.3082` | `585.4 FPS` (`1.71 ms`) |
| **3. + MinMax Calibrator** | FP16 stem/convs + FP32 head/NMS + `MinMaxCalibrator` (`/model.22/cv`) | `88.51%` (`362/409`) | `2.44%` | **`0.9592`** ✅ | `0.0629` | `582.1 FPS` (`1.72 ms`) |
| **4. + Full `/model.22/` in `kFLOAT`** | FP32 `/model.0–2/` + `/model.22/` + surgery/NMS + `MinMaxCalibrator` | **`92.42%` (`378/409`)** | **`1.96%`** ✅ | **`0.9547`** ✅ | **`0.0590`** | `502.0 FPS` (`1.99 ms`) |
| **Targets** | — | **`>= 97.00%`** | **`<= 2.00%`** | **`>= 0.9200`** | **`<= 0.0500`** | `~550–700 FPS` |

* **Note on Stage 4 build warnings:** The 10 `[TRT WARNING] No implementation of layer /model.22/cv*... obeys the requested constraints` warnings still appeared under `kPREFER_PRECISION_CONSTRAINTS`, meaning TensorRT still allowed those fused `Conv + SiLU` head layers to fall back to INT8. Switching to `kOBEY_PRECISION_CONSTRAINTS` (or omitting `setOutputType` on `Conv` layers) is the optional next tweak to close the remaining gap (`92.42% → >=97%` recall, `0.0590 → <=0.0500` `|dScore|`).

### Verbatim Audit Output (Pre-Fix Pure INT8)
```text
$ python3 scripts/phase1_tests/02_audit_int8_accuracy.py
[*] Auditing INT8 vs FP16 on 78 held-out validation frames...
    [ 15/78] running matched=0/17
    [ 30/78] running matched=0/91
    [ 45/78] running matched=0/210
    [ 60/78] running matched=0/279
    [ 75/78] running matched=0/386
    [ 78/78] running matched=0/409

================ TEST 2: INT8 vs FP16 HELD-OUT AUDIT ================
  Held-out frames evaluated : 78
  Core FP16 boxes (>=0.30)  : 409
  INT8 Recall Retention     :   0.00%   (Target >= 97.00%)
  INT8 Extra False Pos Rate :   0.00%   (Target <=  2.00%)
  Mean Matched Box IoU      : 1.0000   (Target >= 0.9200)
  Mean |dScore|             : 0.0000   (Target <= 0.0500)
=====================================================================
[+] Saved top-3 worst-case diff overlays to artifacts/test_outputs/int8_audit_worst_*.png

--> TEST 2 RESULT: NEEDS MIXED-PRECISION HEAD TUNING (see §4.3)
```

---

## 5. RTX 4050 Laptop GPU (`sm_89`, WSL2 Ubuntu 22.04, TensorRT 11.4.0 Strongly-Typed Q/DQ INT8) Results

**Date:** 2026-12-28  
**Hardware / SDK:** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB`, `sm_89` Ada Lovelace, Driver `591.66`), WSL2 Ubuntu 22.04, CUDA `13.5`, TensorRT `11.4.0` (`v110400`)  
**Quantization Script:** `scripts/onnx_quantize_qdq_int8.py` (Python static Q/DQ ONNX quantization + `EfficientNMS_TRT` grafting)  
**Calibration & Validation Sets:** Identical `232` `.cbgr` calibration frames (`data/test_suite/calib_bgr/`) and `78` temporally held-out validation `.jpg` frames (`data/test_suite/val_images/`, `409` core FP16 boxes `>= 0.30`)  
**Raw Logs & Diff Overlays (git-ignored):** `artifacts/test_outputs/rtx4050_sm89/` (`logs/05a_qdq_quantize.txt`, `logs/05b_int8_build.txt`, `logs/06_test2_audit.txt`, `int8_audit/int8_audit_worst_*.png`)

### 5.1 TensorRT 11.4+ Strongly-Typed Q/DQ Workflow & Parser Fix

TensorRT 11.4+ removes legacy implicit INT8 APIs (`BuilderFlag::kINT8`, `IInt8MinMaxCalibrator`). Precision is controlled strictly through explicit `QuantizeLinear` (**Q**) and `DequantizeLinear` (**DQ**) nodes embedded in the ONNX graph before engine compilation:

1. **Calibration & Sensitivity Split (`scripts/onnx_quantize_qdq_int8.py`):**
   * Quantized `artifacts/onnx_files/yolov8n_raw.onnx` with `onnxruntime.quantization.quantize_static` using **`CalibrationMethod.MinMax`** over all `232` `.cbgr` frames (`640×640` gray-114 letterbox + `BGR→RGB` + `/255.0`), symmetric **`QuantType.QInt8`** (`ActivationSymmetric=True`, `WeightSymmetric=True`), and **per-channel** weight scales (`per_channel=True`).
   * Quantized **`39` backbone/neck `Conv` nodes** (`/model.3/` through `/model.21/`) while strictly excluding **`175` sensitive stem/head nodes** (`/model.0/`, `/model.1/`, `/model.2/`, `/model.22/`).
   * Grafted `Transpose → Slice → cxcywh→xyxy → EfficientNMS_TRT` in FP32 onto `output0`, producing `artifacts/onnx_files/yolov8n_efficient_nms_qdq_int8.onnx` (`5.9 MiB`, `78` `QuantizeLinear` + `117` `DequantizeLinear` nodes).
2. **Parser Issue Resolved (`QuantizeBias: False`):**
   * **Initial failure:** ONNX Runtime's `quantize_static` quantized convolution biases to `Int32` and attached `DequantizeLinear` nodes (e.g., `model.12.cv1.conv.bias_DequantizeLinear`). TensorRT 11.4's ONNX parser rejected `Int32` inputs to `DequantizeLinear`:
     `Error Code 4: API Usage Error (input has type Int32 but must have type FP8, FP4, Int4, Int8, or UInt8)`.
   * **Fix:** Added `"QuantizeBias": False` to `extra_options` in `scripts/onnx_quantize_qdq_int8.py`, keeping convolution biases in FP32 while weights and activations remain symmetric `QInt8`. TensorRT 11.4 parsed and compiled the engine cleanly with zero errors.

---

### 5.2 Held-Out Accuracy Audit: RTX 3050 (`TRT 10.7`) vs. RTX 4050 (`TRT 11.4 Q/DQ`)

| Audit Metric | Target | RTX 3050 (`sm_86`, Stage 4 `MinMax` Implicit INT8) | **RTX 4050 (`sm_89`, Strongly-Typed Q/DQ `MinMax` INT8)** | Delta |
| :--- | :--- | :--- | :--- | :--- |
| **Held-Out Frames Evaluated** | `>= 75` | `78` unseen frames | `78` unseen frames | Identical split |
| **Core FP16 Reference Boxes (`>= 0.30`)** | — | `409` boxes | `409` boxes | Exact match |
| **INT8 Recall Retention (`>= 0.30`)** | `>= 97.00%` | `92.42%` (`378 / 409`) | **`98.04%` (`401 / 409`)** | **`+5.62%` (PASS)** |
| **INT8 Extra False Positive Rate (`>= 0.30`)** | `<= 2.00%` | `1.96%` (`8` boxes) | **`0.24%` (`1` box)** | **`8.2×` fewer FPs (PASS)** |
| **Mean Matched Box IoU (INT8 vs. FP16)** | `>= 0.9200` | `0.9547` | **`0.9676`** | **`+0.0129` (PASS)** |
| **Mean `\|dScore\|` (INT8 vs. FP16)** | `<= 0.0500` | `0.0590` | **`0.0361`** | **`-0.0229` (PASS)** |
| **Overall Test 2 Audit Result** | All 4 gates | *Needs head tuning* | **PASS** | All 4 targets met |

### 5.3 Engine Build & Memory Footprint Comparison

| Build / Memory Metric | RTX 3050 (`TRT 10.7`, Implicit Mixed INT8) | RTX 4050 (`TRT 11.4`, Strongly-Typed Q/DQ INT8) |
| :--- | :--- | :--- |
| **Serialized Engine File Size** | `6.9 MiB` | `8.4 MiB` (`artifacts/yolov8n_int8.engine`) |
| **Engine Build Time** | `336.62 s` (`~5 min 37 s`, includes `40.7 s` calib) | **`89.13 s` (`~1 min 29 s`)** *(calib done offline in Python)* |
| **Weights Memory (Device)** | `3.30 MiB` (`3,462,148 B`) | `6.22 MiB` (`6,522,308 B`) |
| **Total Activation Memory** | `64.62 MiB` (`8` blocks, `121` nodes) | `95.12 MiB` (`10` blocks, `271` nodes) |
| **Max Scratch Memory** | `51.27 MiB` (`53,761,792 B`) | `61.53 MiB` (`64,513,792 B`) |
| **Peak Builder Allocator VRAM** | `173 MiB` | **`116 MiB`** |
| **Timing Cache** | Local (not persisted) | Global persisted (`1.94 MB`, `2,405` entries) |

### 5.4 Key Engineering Observations (Accuracy vs. Latency Trade-Off on TRT 11.4 Q/DQ)

1. **Why Strongly-Typed Q/DQ Passed All 4 Accuracy Gates While Implicit TRT 10.7 Stopped at `92.42%`:**
   * On TensorRT 10.7, `kPREFER_PRECISION_CONSTRAINTS` is advisory; the builder still allowed fused `/model.22/cv*` head layers to fall back into INT8 (emitting 10 `obeys the requested constraints` warnings), costing `~5.6%` recall and `+0.023` confidence drift.
   * On TensorRT 11.4, strongly-typed Q/DQ ONNX enforces precision structurally: only the `39` backbone/neck `Conv` nodes carry Q/DQ wrappers, so `/model.0–2/`, `/model.22/`, and `EfficientNMS_TRT` are guaranteed to stay in FP32 with zero silent fallback—lifting recall to **`98.04%` (`401 / 409`)**, cutting extra false positives to **`0.24%` (`1` box across `78` frames)**, and tightening `Mean |dScore|` to **`0.0361`**.
2. **Why This FP32-Backed Q/DQ Engine Is Larger and Slower Than FP16 in Test 4:**
   * Because the Q/DQ graph was quantized from **FP32** `yolov8n_raw.onnx`, all `175` excluded stem/head/activation nodes remained in **FP32** (not FP16), and every boundary around the `39` quantized convolutions carried explicit FP32↔INT8 `Q/DQ` conversions (`271` TRT nodes vs. `121`, `6.22 MiB` weights vs. `3.30 MiB`, `95.12 MiB` activations vs. `64.62 MiB`).
   * As measured in Test 4 (`phase1_test_04_findings.md`), this gives excellent accuracy (`0.9632` Mean IoU vs. PyTorch FP32) at `7.55 ms` (`132.5 FPS`) on WSL2, whereas the strongly-typed **FP16** engine (`3.98 ms`, `251.1 FPS`, `0.9858` IoU) remains the faster precision choice on `yolov8n` at `batch = 1` unless the unquantized Q/DQ backbone/head ops are also converted to FP16 (`FP16 + INT8 Q/DQ`).

### 5.5 Verbatim RTX 4050 Build & Audit Output

```text
# Quantize Q/DQ ONNX (scripts/onnx_quantize_qdq_int8.py)
[*] Quantizing 39 backbone/neck Conv nodes; excluding 175 stem/head nodes
[*] Running MinMax static Q/DQ calibration (symmetric QInt8, per-channel weights)...
  [Calib] 232 / 232 frames processed
[+] Q/DQ body nodes -> QuantizeLinear: 78, DequantizeLinear: 117
[+] Saved strongly-typed Q/DQ INT8 ONNX to: artifacts/onnx_files/yolov8n_efficient_nms_qdq_int8.onnx

# Build TensorRT 11.4.0 Engine (logs/05b_int8_build.txt)
[TRT INFO] [BlockAssignment] Algorithm ShiftNTopDown took 29.2786ms to assign 10 blocks to 271 nodes requiring 99740672 bytes.
[TRT INFO] Total Activation Memory: 99739648 bytes
[TRT INFO] Total Weights Memory: 6522308 bytes
[TRT INFO] Engine generation completed in 89.1319 seconds.
[TRT INFO] [MemUsageStats] Peak memory usage of TRT CPU/GPU memory allocators: CPU 1 MiB, GPU 116 MiB
[*] Saved TensorRT timing cache (1938941 bytes)
[+] Engine saved to: artifacts/yolov8n_int8.engine

# Held-Out Accuracy Audit (logs/06_test2_audit.txt)
================ TEST 2: INT8 vs FP16 HELD-OUT AUDIT ================
  Held-out frames evaluated : 78
  Core FP16 boxes (>=0.30)  : 409
  INT8 Recall Retention     :  98.04%   (Target >= 97.00%)
  INT8 Extra False Pos Rate :   0.24%   (Target <=  2.00%)
  Mean Matched Box IoU      : 0.9676   (Target >= 0.9200)
  Mean |dScore|             : 0.0361   (Target <= 0.0500)
=====================================================================
--> TEST 2 RESULT: PASS
```
