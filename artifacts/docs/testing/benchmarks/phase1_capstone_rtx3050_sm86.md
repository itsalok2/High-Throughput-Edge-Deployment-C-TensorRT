# Phase 1 Capstone 4-Way Real-Video Benchmark Report — RTX 3050 (`sm_86`)

- **GPU / Driver:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU, 550.163.01`
- **OS / Toolchain:** Native Debian 13 (`trixie`), CUDA `12.4`, TensorRT `10.7.0`, `g++-13` (C++20)
- **Real Input Clip:** `data/highway_alot_car.mp4` (`1920×1080`, `50` unique frames cycled across `500` timed frames after `20` warmup frames)
- **Thresholds:** `imgsz=640`, `conf=0.25`, `iou=0.45`, `max_det=300`

| Runtime Stack | Precision | Input → Model | Avg (ms) | p50 (ms) | p99 (ms) | Throughput (FPS) | Speedup vs. PyTorch | Peak VRAM (MiB) | Mean IoU vs. FP32 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Python PyTorch (`ultralytics`)** | FP32 | `1920x1080 -> 640` | 4.48 | 4.44 | 5.14 | **223.4** | **1.00×** | 170* | 1.000 (ref) |
| **2. Python ONNX Runtime (`CPUExecutionProvider`)** | FP32 (CPU) | `1920x1080 -> 640` | 34.28 | 33.58 | 85.17 | **29.2** | **0.13×** | 0 | 0.9997 |
| **3. C++20 TensorRT (`DoubleBufferedPipeline`)** | FP16 | `1920x1080 -> 640` | 1.89 | 1.86 | 2.35 | **529.2** | **2.37×** | 206 | 0.9867 |
| **4. C++20 TensorRT (Real-Calibrated)** | INT8 | `1920x1080 -> 640` | 1.67 | 1.63 | 2.17 | **598.6** | **2.68×** | 194 | 0.9501 |

*\*Notes:*
- *PyTorch VRAM (`170 MiB`) reflects `torch.cuda.max_memory_reserved()` (allocator only, excluding PyTorch's ~300+ MiB CUDA runtime context); TensorRT's `194–206 MiB` reflects full `nvidia-smi` process GPU memory (CUDA context + serialized engine + double-buffered 1080p slots).*
- *ONNX Runtime ran on `CPUExecutionProvider` because `onnxruntime-gpu` was not installed in this environment.*
- *Engine files used: `artifacts/yolov8n_efficient_nms.engine` (FP16, `9.4 MiB`) and `artifacts/yolov8n_int8.engine` (MinMax mixed-precision INT8, `7.0 MiB`).*
