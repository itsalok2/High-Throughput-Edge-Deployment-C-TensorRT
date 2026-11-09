### `std::unique_ptr` (Exclusive Ownership)
- **Mechanic**: Exactly **one** pointer owns the heap memory address at any time. It cannot be copied, only moved (`std::move`).
- **Cleanup**: Automatically frees memory the moment that single pointer goes out of scope.
- **Cost**: Zero runtime overhead. It has the exact same memory size and speed as a raw pointer.
- **Use Case**: Default choice for 95% of CV pipelines (e.g., frame buffers, model weights, TensorRT execution contexts).

---

### `std::shared_ptr` (Shared Ownership)
- **Mechanic**: **Multiple** pointers can point to the exact same heap memory address simultaneously. It can be copied freely.
- **Cleanup**: Maintains an internal integer counter (reference count). Every copy increments the count by 1; every destruction decrements it by 1. Memory is freed only when the last pointer leaves scope (count drops to 0).
- **Cost**: Minor overhead due to atomic reference counting and control block memory.
- **Use Case**: Producer-consumer multithreading where multiple worker threads share and process the exact same frame independently.

---

### Rule of Thumb
Always default to **`std::unique_ptr`**. Only switch to **`std::shared_ptr`** when multiple independent components must share ownership of the same memory.

---

### 1. Two Critical Facts About Smart Pointers in Edge AI

1. **`.get()` Bridges Modern C++ to C/CUDA APIs:**
   Libraries like CUDA (`cudaMemcpy`) and TensorRT (`enqueueV3`) do not understand `std::unique_ptr`. They only accept raw `float*` or `void*`. 
   Use `.get()` to pass the underlying memory address to external APIs without losing ownership:
   ```cpp
   cudaMemcpy(d_buffer, chw_tensor.get(), bytes, cudaMemcpyHostToDevice);
   ```
2. **Passing to Functions:**
   Never pass a `std::unique_ptr` by value (it will not compile because it cannot be copied). Pass the raw pointer via `.get()` or pass a reference `const std::unique_ptr<float[]>&`.

---