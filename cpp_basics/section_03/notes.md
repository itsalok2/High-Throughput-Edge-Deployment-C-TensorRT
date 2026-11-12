Here is **Section 0.3: Move Semantics, Rvalues (`&&`) & Zero-Copy Frame Passing**, explained in plain, simple terms.

---

### 1. Bird's-Eye View
Move semantics let a destination variable take over the heap memory pointer owned by a source variable, instead of copying every byte in that memory. Instead of duplicating 30 MB of pixel data, the CPU copies only the **8-byte memory address** and sets the old variable's pointer to `nullptr`.

---

### 2. Concrete Objective
Write a C++ program that creates a large heap buffer (like your 28.67 MB CHW tensor or a 25 MB 4K frame), passes it into a function or queue using `std::move()`, and profiles the execution time difference between **copying** the buffer vs. **moving** the buffer.

---

### 3. Utility
In real-time video pipelines, frames move across different stages or threads:
1. Thread 1 reads a frame from the video/camera.
2. Thread 2 preprocesses it into a CHW tensor.
3. Thread 3 sends it to TensorRT.

Using `std::move()`, you transfer ownership of the `std::unique_ptr<float[]>` (or frame container) from one stage to the next in **0.00 ms** without duplicating bytes in RAM.

---

### 4. Purpose & The Need
- **The Problem Without It**:
  1. Copying 25–30 MB of memory byte-by-byte takes ~6–8 ms on the CPU and temporarily consumes double the RAM. At 30–60 FPS, copying wastes a huge part of your time budget before the AI model even runs.
  2. `std::unique_ptr` cannot be copied at all (because only one pointer is allowed to own the memory). Without moving, you could never transfer a `std::unique_ptr` to a queue or another thread.
- **Why It Is Needed**:
  Moving takes constant $O(1)$ time (just a few CPU instructions to swap an 8-byte pointer address), whether the frame is 10 KB or 100 MB.

---

### How the Mechanics Work (3 Simple Rules)

1. **Lvalue (Named Variable)**: A variable that has a name and stays alive across multiple lines (e.g., `auto ptr = std::make_unique<float[]>(100);`).
2. **Rvalue (`&&`)**: A temporary value that is about to expire, or a variable marked as safe to steal from. An rvalue reference is written with two ampersands: `Type&&`.
3. **What `std::move(x)` Actually Does**:
   `std::move(x)` does **not** move any data in RAM. It is simply a compiler cast that turns an lvalue `x` into an rvalue (`&&`). This tells the receiving variable or function: *"Take `x`'s heap address directly, and set `x` to `nullptr`."*

#### Quick Code Look:
```cpp
// chw_tensor owns the 30 MB address (e.g., 0x7f1000)
std::unique_ptr<float[]> chw_tensor = std::make_unique<float[]>(total_floats);

// Ownership moves to dst_tensor. chw_tensor becomes nullptr.
// Zero pixels are copied!
std::unique_ptr<float[]> dst_tensor = std::move(chw_tensor);
```

---
