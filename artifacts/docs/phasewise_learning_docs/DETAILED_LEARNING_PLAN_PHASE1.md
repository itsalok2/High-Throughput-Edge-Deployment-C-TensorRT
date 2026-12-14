# Phase 1: High-Throughput Edge Deployment & C++ TensorRT
## Step-by-Step Beginner-to-Master Learning Plan

Welcome to the **1_learning** directory. This master plan breaks down Phase 1 into **15 sequential, bite-sized steps**.
Every single concept, variable, data layout, and hardware interaction is introduced sequentially from first principles before any code is executed.

---

### Step 0: The Compilation Environment & CUDA Error Handling
* **Topic Name:** CUDA & C++ Compilation Toolchain + The `CUDA_CHECK` Macro
* **Objective:** Understand how the CUDA compiler (`nvcc`) interacts with the host compiler (`g++`), how the CUDA runtime reports errors asynchronously, and how to write a bulletproof error checking macro.
* **Its Necessity:** In C++/CUDA, unlike Python, GPU errors do not automatically raise nice traceback exceptions. If an allocation fails or a kernel launch fails, CUDA fails silently and subsequent memory access crashes with `Segmentation fault (core dumped)`.
* **How It Connects Further:** Every single file in our C++ codebase will use this macro to ensure 100% crash safety.
* **Its Utility:** Eliminates 90% of beginner debugging time by reporting the exact file, line number, CUDA error string, and error code immediately when a failure occurs.
* **Target File:** `1_learning/include/common/error_handling.hpp`

---

### Step 1: The Hardware Reality — Host Memory vs. Device Memory
* **Topic Name:** Virtual Memory, Pageable RAM, and the PCIe Bus Bottleneck
* **Objective:** Learn physically what happens in CPU DRAM and GPU VRAM when an image moves over the PCIe bus. Understand why standard `malloc` and `std::vector` allocate *pageable* memory.
* **Its Necessity:** Standard memory can be moved or swapped to disk by the Linux Virtual Memory Manager. Because the GPU PCIe DMA engine bypasses the CPU and needs fixed physical addresses, standard `cudaMemcpy` forces the driver to allocate an invisible staging buffer and copy the data *twice*.
* **How It Connects Further:** Leads directly to using page-locked (pinned) memory (`cudaMallocHost`) to enable single-copy direct DMA transfers.

Normally, CPU memory (RAM) is moveable—the operating system can shift it around or swap it to disk anytime. Because the GPU hardware can only grab data from a fixed, permanent physical address, standard transfers must make two stops:
* CPU copies data from your moveable memory into a temporary "fixed" buffer.
* The GPU then copies it from that temporary buffer over the PCIe bus into VRAM.

  * Page-locked (pinned) memory (`cudaMallocHost`): You tell the OS, "Lock this RAM in place—never move it or swap it."
  * Single-copy direct DMA transfer: Because the memory's physical address is guaranteed not to change, the GPU's hardware engine can read the data directly from your RAM into GPU VRAM in one single trip, skipping the middleman buffer completely.
* **Its Utility:** Doubles host-to-device transfer bandwidth (e.g. from ~6 GB/s to ~12+ GB/s over PCIe 4.0).
* **Target File:** `1_learning/include/memory/device_buffer.hpp` & `1_learning/include/memory/host_pinned_buffer.hpp`

---

### Step 2: Modern C++ Custom Allocators (`CudaPinnedAllocator<T>`)
* **Topic Name:** STL Allocators for Pinned Host Memory
* **Objective:** Understand how C++ STL containers manage memory using allocator classes, and build a custom `std::allocator`-compatible class that routes memory requests through `cudaMallocHost` and `cudaFreeHost`.
* **Its Necessity:** We want to write modern C++ code using `std::vector<uint8_t, CudaPinnedAllocator<uint8_t>>` without manual raw pointers, manual `free()`, or memory leaks.
* **How It Connects Further:** Used by the video frame receiver, the calibration dataset loader, and the pipeline buffers.
* **Its Utility:** Produces clean, idiomatic, RAII-safe C++ code that is production-grade.
* **Target File:** `1_learning/include/memory/cuda_pinned_allocator.hpp`

---

### Step 3: CUDA Streams & Asynchronous Memory Transfers (`cudaMemcpyAsync`)
* **Topic Name:** Concurrency with CUDA Streams (`cudaStream_t`)
* **Objective:** Understand the CUDA command queue. Learn the difference between synchronous `cudaMemcpy` (which freezes the CPU) and `cudaMemcpyAsync` (which returns control to the CPU in microseconds).
* **Its Necessity:** If you use synchronous copies, the CPU waits idle while the PCIe bus copies data, and the GPU waits idle while the CPU reads frames.
* **How It Connects Further:** Forms the foundational mechanism of the Week 4 Ping-Pong Double Buffering engine.
* **Its Utility:** Eliminates CPU-GPU lockstep, enabling true overlapping of frame loading, preprocessing, and inference.
* **Target File:** `1_learning/src/memory/cuda_memory_benchmark.cpp`

---

### Step 4: Jetson & Edge SoC Architecture (Unified Memory & Zero-Copy)
* **Topic Name:** Unified Memory Architecture (UMA) on Jetson vs. Discrete GPUs
* **Objective:** Understand how NVIDIA Jetson (Orin / Xavier) differs from a PC with an RTX card. Learn `cudaHostAllocMapped` and `cudaHostGetDevicePointer`.
* **Its Necessity:** On embedded Jetson devices, CPU and GPU share the exact same physical LPDDR DRAM chips. Copying data between them over a fake bus wastes power, memory bandwidth, and time.
* **How It Connects Further:** Gives our engine cross-platform portability: high-speed DMA on PCIe desktops and true zero-copy (0 ms) on Jetson edge devices.
* **Its Utility:** Essential knowledge for NVIDIA Jetson robotics and edge vision contracts.
* **Target File:** `1_learning/include/memory/unified_zero_copy_buffer.hpp`

---

### Step 5: Deconstructing Object Detection Output Tensors
* **Topic Name:** The Anatomy of YOLO Output Tensors (`[batch, 84, 8400]`)
* **Objective:** Understand the exact mathematical meaning of the numbers produced by YOLOv8 / YOLOv11 detectors:
  * Why 84? (4 bounding box coordinates: $c_x, c_y, w, h$ + 80 class probability scores).
  * Why 8400? ($80\times80 + 40\times40 + 20\times20 = 6400 + 1600 + 400 = 8400$ spatial anchors across P3, P4, P5 feature pyramids).
* **Its Necessity:** You cannot optimize an ONNX model if you do not understand its internal tensor dimensions, data types, and layout.
* **How It Connects Further:** Directly guides how we slice the ONNX graph in ONNX Graph Surgeon.
* **Its Utility:** Enables you to adapt the C++ engine to ANY object detector (YOLOv8, YOLOv11, RT-DETR, custom heads).
* **Target File:** `1_learning/scripts/export_yolo_onnx.py`

---

### Step 6: ONNX Graph Surgery — Slicing Decoupled Heads
* **Topic Name:** Graph Parsing & Tensor Slicing with `onnx_graphsurgeon`
* **Objective:** Load an ONNX model into Python, transpose the shape from `[batch, 84, 8400]` to `[batch, 8400, 84]`, and cleanly slice it into `boxes: [batch, 8400, 4]` and `scores: [batch, 8400, 80]`.
* **Its Necessity:** TensorRT's high-speed NMS plugin requires bounding boxes and class scores as two separate input tensors.
* **How It Connects Further:** Prepares the decoupled tensors for coordinate transformation and plugin insertion.
* **Its Utility:** Replaces messy Python post-processing loops with clean graph connections.
* **Target File:** `1_learning/scripts/onnx_surgery_step1_slice.py`

---

### Step 7: ONNX Graph Surgery — Center-to-Corner Coordinate Math
* **Topic Name:** Building Math Operation Nodes in ONNX Graph Surgeon
* **Objective:** Graphsurgeon nodes for arithmetic operations:
  $$x_1 = c_x - 0.5 \cdot w, \quad y_1 = c_y - 0.5 \cdot h$$
  $$x_2 = c_x + 0.5 \cdot w, \quad y_2 = c_y + 0.5 \cdot h$$
* **Its Necessity:** Non-Maximum Suppression (NMS) checks Intersection over Union (IoU), which mathematically requires corner coordinates $[x_1, y_1, x_2, y_2]$, not center-width-height.
* **How It Connects Further:** Connects directly into the input of the `EfficientNMS_TRT` plugin.
* **Its Utility:** Eliminates CPU bounding box decoding math; the GPU outputs final display-ready pixel coordinates directly.
* **Target File:** `1_learning/scripts/onnx_surgery_step2_coords.py`

---

### Step 8: ONNX Graph Surgery — Grafting `EfficientNMS_TRT`
* **Topic Name:** NVIDIA TensorRT Plugin Grafting & Graph Pruning
* **Objective:** Create the `EfficientNMS_TRT` custom operator node, set all its attributes (`score_threshold`, `iou_threshold`, `max_output_boxes`, `score_activation`), connect graph outputs, and run dead code elimination (`graph.cleanup()`).
* **Its Necessity:** Standard ONNX NMS nodes are slow and cause CPU fallbacks. `EfficientNMS_TRT` executes fused on GPU in $<0.2\text{ ms}$.
* **How It Connects Further:** Produces the final, optimized ONNX model that will be compiled into a TensorRT plan.
* **Its Utility:** The single most lucrative skill for high-speed edge deployment contracts ($75–$120/hr).
* **Target File:** `1_learning/scripts/onnx_surgery_efficient_nms.py`

---

### Step 9: The Image Preprocessing Bottleneck & Inverse Affine Letterbox Geometry
* **Topic Name:** Coordinate Geometry, Aspect Ratio Preservation, and the $2\times3$ Affine Matrix
* **Objective:** Derive the mathematical equations for Letterboxing (resizing an image into $640\times640$ without stretching or distorting objects) and calculate the *inverse* affine transformation matrix.
* **Its Necessity:** If you stretch an image, object shapes deform and detection accuracy drops. But CPU OpenCV resizing takes 15–25 ms per frame, ruining edge performance.
* **How It Connects Further:** The inverse affine matrix is passed directly to our custom CUDA preprocessing kernel and our un-letterboxing detection parser.
* **Its Utility:** Guarantees maximum model accuracy while setting up sub-millisecond GPU execution.
* **Target File:** `1_learning/include/preprocess/cuda_preprocess.cuh`

---

### Step 10: Writing the Fused Preprocessing CUDA Kernel
* **Topic Name:** Writing a Custom 2D CUDA Kernel (`.cu`) from Scratch
* **Objective:** Understand GPU grids, thread blocks (`blockDim`, `gridDim`, `threadIdx`, `blockIdx`), sub-pixel bilinear interpolation weights, and memory coalescing.
* **Its Necessity:** Replaces three separate OpenCV calls (`resize` + `cvtColor` + `blobFromImage`) with a single fused kernel pass.
* **How It Connects Further:** Outputs planar float32 memory directly into the TensorRT input buffer.
* **Its Utility:** Slashes preprocessing latency from $20\text{ ms}$ on CPU down to $0.25\text{ ms}$ on GPU (an **80x speedup**).
* **Target File:** `1_learning/src/preprocess/cuda_preprocess.cu`

---

### Step 11: TensorRT C++ API — The Logger, Builder, and Parser
* **Topic Name:** Core TensorRT Architecture (`nvinfer1::ILogger`, `IBuilder`, `INetworkDefinition`, `nvonnxparser::IParser`)
* **Objective:** Understand the TensorRT compilation lifecycle: how ONNX operators are converted into TensorRT internal layers, how to capture diagnostic logs, and how memory is allocated.
* **Its Necessity:** TensorRT is a C++ library with strict ownership semantics. Using raw pointers incorrectly leads to memory leaks or segfaults.
* **How It Connects Further:** The foundation for compiling `.engine` plans.
* **Its Utility:** Eliminates dependency on slow Python inference frameworks.
* **Target File:** `1_learning/include/engine/trt_logger.hpp`

---

### Step 12: Dynamic Shapes & Optimization Profiles (`IOptimizationProfile`)
* **Topic Name:** Dynamic Batching, Optimization Profiles, and Engine Plan Serialization
* **Objective:** Configure dynamic input dimensions ($kMIN, kOPT, kMAX$), understand how TensorRT benchmarks kernel tactics for your specific GPU architecture, and save the compiled engine to disk.
* **Its Necessity:** In real-world edge systems, camera feeds or batch sizes may vary dynamically. We want dynamic flexibility with static-level speed.
* **How It Connects Further:** Produces the `.engine` binary file loaded by our C++ production runner.
* **Its Utility:** Allows the engine to adapt to single-stream ($batch=1$) or multi-camera streams ($batch=4, 8$) dynamically.
* **Target File:** `1_learning/src/engine/trt_engine.cpp` & `1_learning/include/engine/trt_engine.hpp`

---

### Step 13: INT8 Post-Training Quantization (PTQ) & KL Divergence Math
* **Topic Name:** 8-Bit Quantization, Dynamic Range, and `IInt8EntropyCalibrator2`
* **Objective:** Derive the math of mapping FP32 $[-f_{max}, +f_{max}]$ to INT8 $[-128, +127]$. Understand why max-scaling fails and why Kullback-Leibler (KL) divergence finds the optimal threshold $T$ that preserves accuracy.
* **Its Necessity:** INT8 doubles inference throughput and cuts VRAM by 65%, but without calibration, mAP drops.
* **How It Connects Further:** Feeds calibration data to the TensorRT builder during engine compilation.
* **Its Utility:** Enables heavy models to run smoothly on low-power 6 GB GPUs or edge Jetson devices.
* **Target File:** `1_learning/include/engine/trt_int8_calibrator.hpp`

---

### Step 14: Ping-Pong Double-Buffered Streaming Pipeline
* **Topic Name:** Multi-Stream Asynchronous Double Buffering
* **Objective:** Build a two-slot ping-pong buffer where Stream 0 transfers and preprocesses Frame $t+1$ while Stream 1 executes TensorRT inference on Frame $t$.
* **Its Necessity:** Completely eliminates "GPU starvation bubbles" where the GPU sits idle waiting for the next camera frame.
* **How It Connects Further:** The core architectural engine that powers the entire production video processing loop.
* **Its Utility:** Maximizes GPU saturation and pushes frame rates from ~140 FPS to ~290+ FPS.
* **Target File:** `1_learning/include/pipeline/double_buffered_pipeline.hpp`

---

### Step 15: The Complete End-to-End Runner & Benchmarking Suite
* **Topic Name:** End-to-End System Integration, CLI Flags, and Latency Profiling (p50, p90, p95, p99)
* **Objective:** Wire together memory, fused preprocessing, TensorRT engine, and post-processing into a single high-throughput executable with CLI flags (`--build`, `--run`, `--benchmark`).
* **Its Necessity:** Production systems require clean CLI interfaces, automated profiling, and p99 SLA guarantees.
* **How It Connects Further:** This is your final Phase 1 portfolio deliverable to showcase to high-paying clients.
* **Its Utility:** Proves a 4x–7x speedup and 65% VRAM reduction over Python PyTorch on identical hardware.
* **Target File:** `1_learning/src/main.cpp` and `1_learning/CMakeLists.txt`
