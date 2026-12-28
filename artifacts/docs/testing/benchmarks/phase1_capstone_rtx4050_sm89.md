# Phase 1 Capstone 4-Way Real-Video Benchmark Report — RTX 4050 (`sm_89`)

- **GPU / Driver:** `NVIDIA GeForce RTX 4050 Laptop GPU, 591.66` (`6141 MiB`, Ada Lovelace `sm_89`)
- **OS / Toolchain:** WSL2 Ubuntu 22.04 (Windows WDDM `/dev/dxg`), CUDA `13.5`, TensorRT `11.4.0` (`v110400`), C++20
- **Real Input Clip:** `data/highway_alot_car.mp4` (`1920×1080`, `50` unique frames cycled across `500` timed frames after `20` warmup frames)
- **Thresholds:** `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB)* | Mean IoU vs. FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 (CUDA) | `1920x1080 -> 640` | 26.29 | 24.45 | 45.73 | **38.0** | **1.00×** | 60* | 1.000 (ref) |
| **2. Python ONNX Runtime (`CUDAExecutionProvider`)** | FP32 (CUDA) | `1920x1080 -> 640` | 29.90 | 27.19 | 46.86 | **33.4** | **0.88×** | 0* | 0.9998 |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | FP16 | `1920x1080 -> 640` | **3.98** | **3.74** | **10.36** | **251.1** | **6.60×** | 92* | **0.9858** |
| **4. C++20 TensorRT (Q/DQ Real-Calibrated)** | INT8 | `1920x1080 -> 640` | 7.55 | 7.17 | 16.15 | **132.5** | **3.48×** | 102* | **0.9632** |

*\*Notes:*
- *Under WSL2/WDDM, `nvidia-smi --query-compute-apps=pid,used_memory` returns `N/A` per PID. The values above are partial fallback telemetry (`60 MiB` = PyTorch allocator only; `0 MiB` = ONNX Runtime has no fallback; `92–102 MiB` = TensorRT execution context allocation log excluding CUDA driver runtime context).*
- *Engine files used: `artifacts/yolov8n_efficient_nms_fp16.engine` (`8.4 MiB`, strongly-typed FP16 ONNX) and `artifacts/yolov8n_int8.engine` (`8.4 MiB`, strongly-typed Q/DQ INT8 ONNX via `scripts/onnx_quantize_qdq_int8.py`, `39` backbone/neck `Conv` nodes in symmetric `QInt8` and `175` stem/head/activation nodes kept in FP32).*
- *Pure GPU compute ceiling (`trtexec` FP16, `1x3x640x640`): **`1.023 ms`** avg (`p99 = 1.205 ms`, **`971.8 FPS`**) — `1.70×` faster silicon than RTX 3050 (`1.74 ms` / `572.4 FPS`), while host-driven per-frame execution under WSL2 pays a Windows WDDM `/dev/dxg` submission/copy tax.*
- *See [phase1_test_04_findings.md](../phase1_test_04_findings.md) for the complete RTX 3050 vs. RTX 4050 analysis.*
