# `1_learning` — Progress & Reference Mapping Guide

This folder is your **step-by-step learning workspace** for **Phase 1 (Weeks 1–4)** of [16_week_advanced_computer_vision_edge_ai_curriculum.html](../../../16_week_advanced_computer_vision_edge_ai_curriculum.html), following [DETAILED_LEARNING_PLAN.md](./DETAILED_LEARNING_PLAN.md).

---

## Why `1_learning/` Has Different Files Than `include/`

The reference folders (`include/`, `src/`, `scripts/`) are structured for production. `1_learning/` splits large concepts into **one small file per step** so you can learn each piece cleanly.

In particular, **`include/memory/cuda_pinned_allocator.hpp` bundles 4 classes in one file**, which `1_learning` splits into 4 separate files:
1. `DeviceBuffer<T>` (lines 87–155) → `1_learning/include/memory/device_buffer.hpp`
2. `HostPinnedBuffer<T>` (lines 157–227) → `1_learning/include/memory/host_pinned_buffer.hpp`
3. `CudaPinnedAllocator<T>` (lines 23–85) → `1_learning/include/memory/cuda_pinned_allocator.hpp`
4. `UnifiedZeroCopyBuffer<T>` (lines 229–278) → `1_learning/include/memory/unified_zero_copy_buffer.hpp`

---

## Where You Are Right Now
* **Curriculum:** Phase 1, Week 2 — Track A (*CUDA Memory Model*)
* **Completed:** Step 0 (`error_handling.hpp`) + first half of Step 1 (`device_buffer.hpp`)
* **Next File to Create:** `1_learning/include/memory/host_pinned_buffer.hpp` (using `HostPinnedBuffer<T>` in `include/memory/cuda_pinned_allocator.hpp` lines 157–227 as reference)

---

## Complete Step-by-Step Mapping (Steps 0–15)

| Step | Topic | Your `1_learning` File | Reference File | Status |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `CUDA_CHECK` Error Handling | `include/common/error_handling.hpp` | `include/common/error_handling.hpp` | Done |
| **1a** | GPU VRAM RAII (`DeviceBuffer<T>`) | `include/memory/device_buffer.hpp` | `include/memory/cuda_pinned_allocator.hpp` (lines 87–155) | Done |
| **1b** | Pinned Host RAM RAII (`HostPinnedBuffer<T>`) | `include/memory/host_pinned_buffer.hpp` | `include/memory/cuda_pinned_allocator.hpp` (lines 157–227) | **Next** |
| **2** | STL Pinned Allocator (`CudaPinnedAllocator<T>`) | `include/memory/cuda_pinned_allocator.hpp` | `include/memory/cuda_pinned_allocator.hpp` (lines 23–85) | Pending |
| **3** | CUDA Streams & `cudaMemcpyAsync` Benchmark | `src/memory/cuda_memory_benchmark.cpp` | `src/memory/cuda_memory_benchmark.cpp` | Pending |
| **4** | Jetson Unified Zero-Copy Memory | `include/memory/unified_zero_copy_buffer.hpp` | `include/memory/cuda_pinned_allocator.hpp` (lines 229–278) | Pending |
| **5** | YOLO Output Tensor Anatomy & ONNX Export | `scripts/export_yolo_onnx.py` | `scripts/export_yolo_onnx.py` | Pending |
| **6** | ONNX Graph Surgery: Slicing Heads | `scripts/onnx_surgery_step1_slice.py` | `scripts/onnx_surgery_efficient_nms.py` | Pending |
| **7** | ONNX Graph Surgery: Center-to-Corner Math | `scripts/onnx_surgery_step2_coords.py` | `scripts/onnx_surgery_efficient_nms.py` | Pending |
| **8** | ONNX Graph Surgery: Grafting `EfficientNMS_TRT` | `scripts/onnx_surgery_efficient_nms.py` | `scripts/onnx_surgery_efficient_nms.py` | Pending |
| **9** | Inverse Affine Letterbox Geometry | `include/preprocess/cuda_preprocess.cuh` | `include/preprocess/cuda_preprocess.cuh` | Pending |
| **10** | Fused 2D CUDA Preprocessing Kernel | `src/preprocess/cuda_preprocess.cu` | `src/preprocess/cuda_preprocess.cu` | Pending |
| **11** | TensorRT Logger, Builder & ONNX Parser | `include/engine/trt_logger.hpp` | `include/engine/trt_logger.hpp` | Pending |
| **12** | Dynamic Shapes & Engine Serialization | `include/engine/trt_engine.hpp` & `src/engine/trt_engine.cpp` | `include/engine/trt_engine.hpp` & `src/engine/trt_engine.cpp` | Pending |
| **13** | INT8 PTQ & KL Divergence Calibrator | `include/engine/trt_int8_calibrator.hpp` | `include/engine/trt_int8_calibrator.hpp` | Pending |
| **14** | Ping-Pong Double-Buffered Pipeline | `include/pipeline/double_buffered_pipeline.hpp` | `include/pipeline/double_buffered_pipeline.hpp` | Pending |
| **15** | End-to-End Runner & Benchmarking | `src/main.cpp` & `CMakeLists.txt` | `src/main.cpp` & `CMakeLists.txt` | Pending |
