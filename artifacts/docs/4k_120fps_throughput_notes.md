# 4K @ 120 FPS Throughput: The Math, Concerns & Solutions

Notes from testing `yolov8n_efficient_nms.onnx` (FP16) on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (TensorRT 10.7.0, CUDA 12.4).

---

## 1. Real `trtexec` Benchmark Numbers (640×640 Input, FP16)

Command run:
```bash
trtexec --onnx=1_learning/artifacts/onnx_files/yolov8n_efficient_nms.onnx --fp16
```

| Metric | Measured Result | What It Means |
| :--- | :--- | :--- |
| **Throughput** | **572.35 qps** (~572 FPS) | Max inferences per second the GPU can sustain |
| **GPU Compute Time** | **1.74 ms** mean (`1.81 ms` p99) | Time spent running the neural network + `EfficientNMS_TRT` |
| **H2D Latency** | **0.52 ms** mean | Host (CPU) → Device (GPU) copy time for `640×640` input |
| **D2H Latency** | **0.019 ms** mean | Device → Host copy time for final NMS boxes |
| **End-to-End Latency** | **2.28 ms** mean (`2.35 ms` p99) | Total inference + copy latency per frame |

> **Why did GPU fans spin up loudly?**
> `trtexec` first benchmarks dozens of CUDA kernels to pick the fastest ones, then hammers the GPU at 100% for 3 seconds. `nvidia-smi` showed **60°C**—completely safe (thermal limits are ~87°C).

---

## 2. Can It Hit 4K @ 120 FPS? (The Math)

### Frame Time Budget
$$\text{Time budget per frame} = \frac{1000\text{ ms}}{120\text{ FPS}} = \mathbf{8.33\text{ ms}}$$

* **TensorRT FP16 model:** `1.74 ms` GPU compute (`2.28 ms` with copies)
* **Remaining headroom:** `8.33 - 2.28 = ~6.05 ms` per frame

**Verdict:** The **model inference** itself easily handles 120 FPS with huge headroom (under 25% of the frame budget).

---

## 3. Where 4K @ 120 FPS Actually Bottlenecks (Concerns)

Even though TensorRT takes only `1.74 ms`, the **rest of the pipeline** can ruin your FPS if done on the CPU:

### Concern A: Raw 4K Bandwidth & CPU Resize
* One 4K (`3840 × 2160`) RGB `uint8` frame:
  $$3840 \times 2160 \times 3\text{ bytes} = 24,883,200\text{ bytes} \approx \mathbf{24.9\text{ MB / frame}}$$
* At **120 FPS**:
  $$24.9\text{ MB} \times 120 \approx \mathbf{2.99\text{ GB/s}}$$
* Copying 3 GB/s over PCIe and running CPU OpenCV (`resize` + `cvtColor` + `blobFromImage`) takes **~20–30 ms per frame**, dropping a 572 FPS model down to **~35 FPS**.

### Concern B: `640 × 640` vs Native `4K` Model Input
* **4K frame:** `3840 × 2160 = 8,294,400` pixels (~8.3M pixels)
* **YOLO input:** `640 × 640 = 409,600` pixels (~0.41M pixels)
* **Pixel difference:** $8,294,400 / 409,600 = \mathbf{20.25\times}$ more pixels!
* Feeding native `3840×2160` straight into YOLO without shrinking makes the network do **~20× more math**, dropping an RTX 3050 to ~25–30 FPS.

---

## 4. Production Solutions (How Industry Pipelines Solve This)

1. **Standard 4K Pipeline (What This Project Builds):**
   * Decode video on GPU (**NVDEC**) so the 4K frame stays in VRAM (avoids the `3 GB/s` CPU→GPU transfer).
   * Run the **Step 10 Fused CUDA Kernel** (`cuda_preprocess.cu`) to shrink `4K → 640×640` + BGR→RGB + normalize + HWC→CHW in **~0.25–0.3 ms** on GPU.
   * Run TensorRT (`1.74 ms`), then scale the output box coordinates back up to `3840×2160` to draw/track on the sharp 4K video.
   * Use **Step 14 Ping-Pong Double Buffering** so Frame $t+1$ preprocesses on Stream 0 while Frame $t$ runs inference on Stream 1.

2. **When You Need to Detect Tiny / Distant Objects in 4K:**
   * **Batch Tiling:** Slice the 4K frame on GPU into a grid of `640×640` tiles (e.g., `batch = 4` or `6`, matching `EngineBuildConfig::max_batch`) and run them in one batched TensorRT call.
   * **`1280 × 1280` + INT8 Quantization (Step 13):** Gives 4× more spatial detail than `640×640` while cutting latency/VRAM roughly in half compared to FP16.

---

## 5. Quick Side Note: Debian 13 (`glibc 2.41`) Fix

If `trtexec` or C++ TensorRT fails with:
`libnvinfer_builder_resource.so.10.7.0: cannot enable executable stack as shared object requires: Invalid argument`

Clear the old `EXECSTACK` ELF flag once with `patchelf`:
```bash
sudo apt install -y patchelf
sudo patchelf --clear-execstack /opt/tensorrt/lib/libnvinfer_builder_resource.so.10.7.0
```
