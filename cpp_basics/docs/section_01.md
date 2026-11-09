# Section 0.1: Memory Layouts, Pointer Mechanics & Heap Allocation for Vision Tensors

> **Prerequisite Runway:** Phase 0 (C++ Systems & Memory Foundations)  
> **Target Video:** `cpp_basics/data/12269404_2320_1080_30fps.mp4` ($2320 \times 1080$ @ 30 FPS)

---

## 1. Concept: Memory Layout of Video Frames (HWC vs. CHW)

In Computer Vision and Deep Learning, tensors in RAM are stored as flat, 1-dimensional arrays. The terms **HWC** and **CHW** specify the dimensional order in which pixel color channels are serialized:

* $\mathbf{H}$ = Height (rows)
* $\mathbf{W}$ = Width (columns)
* $\mathbf{C}$ = Channels (Colors: Red, Green, Blue)

### 1.1 HWC (Interleaved Format — OpenCV & Webcams)

When OpenCV reads a video frame, it stores pixel channels interleaved side-by-side:

```text
Pixel 0          Pixel 1          Pixel 2
[ B,  G,  R ]    [ B,  G,  R ]    [ B,  G,  R ] ...
```

* **Storage pattern:** `[B0, G0, R0, B1, G1, R1, B2, G2, R2, ...]`
* **Pros:** Fast for display hardware, image rendering, and CPU-based point operations.

### 1.2 CHW (Planar Format — Deep Learning & TensorRT)

Neural network inference engines (TensorRT, ONNX Runtime, LibTorch) require planar format:

```text
Plane 0 (Red)   : [ R0, R1, R2, R3, ..., R_N ]
Plane 1 (Green) : [ G0, G1, G2, G3, ..., G_N ]
Plane 2 (Blue)  : [ B0, B1, B2, B3, ..., B_N ]
```

* **Storage pattern:** `[All Reds of entire image] [All Greens] [All Blues]`
* **Why AI Models Require CHW:**
  GPU SIMD/Tensor Cores execute parallel vector instructions across continuous memory chunks. Having all values of the same channel contiguous enables coalesced global memory transactions and vectorized loading into registers in single clock cycles.

---

## 2. Concept: Data Type Expansion & Normalization

OpenCV frames decode to unsigned 8-bit integers (`uint8_t`), whereas Deep Learning models compute over single-precision 32-bit floats (`float`), normalized to $[0.0, 1.0]$.

| Metric | OpenCV Frame (HWC) | TensorRT Tensor (CHW) |
| :--- | :--- | :--- |
| **Data Type** | `uint8_t` (unsigned byte) | `float` (IEEE 754 32-bit) |
| **Value Range** | $0 \dots 255$ | $0.0\text{f} \dots 1.0\text{f}$ |
| **Bytes / Element** | $1\text{ byte}$ | $4\text{ bytes}$ |
| **Formula** | Raw integer from decoder | $\text{pixel\_val} / 255.0\text{f}$ |

### Calculating Memory Footprint ($2320 \times 1080$)

* **Raw OpenCV Frame (HWC, 1 byte/val):**
  $$2320 \times 1080 \times 3 \times 1\text{ byte} = 7{,}516{,}800\text{ bytes} \approx \mathbf{7.52\text{ MB}}$$
* **Neural Network Tensor (CHW, 4 bytes/val):**
  $$2320 \times 1080 \times 3 \times 4\text{ bytes} = 30{,}067{,}200\text{ bytes} \approx \mathbf{30.07\text{ MB}}$$

> [!IMPORTANT]
> The default Linux stack limit is typically **8 MB** (`ulimit -s`). Attempting to allocate $30\text{ MB}$ locally on the stack (`float tensor[...]`) triggers an instant **Segmentation Fault (Stack Overflow)**. Dynamically allocating on the **Heap** via `new float[...]` is mandatory.

---

## 3. Mathematical Formulas for Pointer Indexing

For any pixel at coordinate $(x, y)$ where $x \in [0, 2319]$ and $y \in [0, 1079]$:

### 3.1 Where to READ (HWC / BGR):
```text
base_index = (y * 2320 + x) * 3
Blue  = src[base_index + 0]
Green = src[base_index + 1]
Red   = src[base_index + 2]
```

### 3.2 Where to WRITE (CHW / RGB):
Each plane holds $\text{plane\_size} = 2320 \times 1080 = 2{,}505{,}600\text{ floats}$.
```text
pixel_offset = y * 2320 + x

Red_dest   = dst + (0 * 2505600) + pixel_offset
Green_dest = dst + (1 * 2505600) + pixel_offset
Blue_dest  = dst + (2 * 2505600) + pixel_offset
```

---

## 4. Verification Check

> **Question:** In a CHW buffer of $2320 \times 1080$, how many floats must the write pointer advance to jump from the start of the Red plane to the start of the Green plane?

$$\mathbf{Offset} = \text{Width} \times \text{Height} = 2320 \times 1080 = \mathbf{2{,}505{,}600\text{ floats}}$$

* **Red Plane Start:** Offset `0`
* **Green Plane Start:** Offset `2,505,600` floats ($10{,}022{,}400$ bytes)
* **Blue Plane Start:** Offset `5,011,200` floats ($20{,}044{,}800$ bytes)

---

## 5. Tooling: AddressSanitizer (ASan) & Execution Timing

### 5.1 AddressSanitizer (`-fsanitize=address`)

AddressSanitizer is a fast memory error detector built into GCC and Clang that replaces default allocators with instrumented shadow memory.

* **Out-of-Bounds Detection:** Catches invalid offsets (e.g., writing to index `2505601` in a plane of size `2505600`).
* **Memory Leak Detection:** Flags heap memory allocated via `new` that lacks a matching `delete[]` at exit.
* **Use-After-Free Detection:** Stops execution immediately if code accesses memory after it was released.

### 5.2 Execution Timing (`std::chrono`)

In high-throughput video pipelines, a 30 FPS stream allows a strict **$33.3\text{ ms}$ budget per frame** across decoding, preprocessing, model inference, and tracking. Timing ensures raw pointer transformations stay sub-millisecond.

---
