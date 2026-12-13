# Cross-Laptop Migration, Build Errors & TensorRT 10/11 Guardrails (RTX 3050 ↔ RTX 4050)

This document records **every environment/build/runtime error encountered while porting the Phase 1 C++/CUDA/TensorRT codebase from the RTX 3050 laptop to the RTX 4050 laptop**, the forensic steps used to diagnose each one, and every **code guardrail & build-system improvement** added so a **single Git repository (`main`)** compiles and runs seamlessly on both machines.

---

## 1. Two-Machine Environment Matrix

| Component | Laptop A — RTX 3050 (Original Dev) | Laptop B — RTX 4050 (Ported Target) | Compatibility Impact |
| :--- | :--- | :--- | :--- |
| **GPU & Compute Cap** | RTX 3050 6GB (`Ampere`, `sm_86`) | RTX 4050 6GB (`Ada Lovelace`, `sm_89`) | `.engine` & `build/` are GPU-specific; never share across GPUs |
| **OS / Kernel** | Native Debian 13 (`trixie`) | WSL2 Ubuntu 22.04 (Windows WDDM `/dev/dxg`) | WSL2 adds WDDM Host→Device copy overhead & NTP clock steps |
| **Host C++ Compiler** | GCC 14 default (`g++-13` for `nvcc`) | GCC 11.4 | Debian 13 needs `gcc-13`/`g++-13` preset |
| **CMake Version** | Newer CMake (3.25+) | CMake `3.22.1` | CMake 3.22 only supports up to `CUDA17` (not `CUDA20`) |
| **CUDA Toolkit** | System CUDA `12.4` | Initially Ubuntu `11.5` + Conda `13.5` partial tools → upgraded to WSL **CUDA `12.8`** | Needed full `/usr/local/cuda` dev toolkit for `sm_89` |
| **TensorRT SDK** | **TensorRT `10.7.0`** (`/opt/tensorrt`) | **TensorRT `11.4.0`** (`/opt/tensorrt`) | TRT 11 removed legacy implicit-precision & INT8 calibrator APIs |

---

## 2. Errors Encountered, Forensic Trails & Fixes

### Error 1: `Target "trt_zero_copy_core" requires language dialect "CUDA20"`
* **Symptom:**
  ```text
  CMake Error in CMakeLists.txt:
    Target "trt_zero_copy_core" requires the language dialect "CUDA20" (with
    compiler extensions), but CMake does not know the compile flags to use to
    enable it.
  ```
* **Root Cause:** Inspecting `/usr/share/cmake-3.22/Modules/Compiler/NVIDIA-CUDA.cmake` (lines 122–125) showed Ubuntu 22.04's CMake `3.22.1` only defines up to `CMAKE_CUDA17` (`CUDA20` support was added in CMake 3.25).
* **Fix (`CMakeLists.txt`):**
  * Changed `set(CMAKE_CUDA_STANDARD 20)` → **`set(CMAKE_CUDA_STANDARD 17)`** while keeping host C++ at `CMAKE_CXX_STANDARD 20`. Our `.cu` preprocessing kernel compiles cleanly under CUDA 17 on all CMake (3.20+) and CUDA (12.x/13.x) versions.

---

### Error 2: `CUDA compiler identification is unknown` & `CUDA_ARCHITECTURES is empty` (`cicc: not found`)
* **Symptom:**
  ```text
  -- The CUDA compiler identification is unknown
  CMake Error in .../CMakeTmp/CMakeLists.txt:
    CUDA_ARCHITECTURES is empty for target "cmTC_9d23a".
  ```
* **Forensic Trail (How It Was Diagnosed):**
  1. Ignored the bottom `CUDA_ARCHITECTURES` error and read the **first** anomaly: `CUDA compiler identification is unknown` (`cmTC_*` = CMake's internal compiler probe).
  2. Opened `build/CMakeFiles/CMakeError.log` and checked the compiler path (`.../miniconda3/envs/football/bin/nvcc`) and exit code **`127`** (*executable not found*).
  3. Read `nvcc -v` sub-commands (`gcc` → `cudafe++` → `cicc`) down to line 32:
     ```text
     sh: 1: /home/alok_kumar/miniconda3/envs/football/bin/../targets/x86_64-linux/nvvm/bin/cicc: not found
     ```
  4. Checked `conda list -n football | grep cuda` and saw Conda only had runtime/tool subsets (`cuda-nvcc-tools`, `cuda-cudart`), missing full dev layout (`targets/x86_64-linux/nvvm/`, `include/cuda_runtime.h`, `lib/libcudart.so`), while Ubuntu's system `nvidia-cuda-toolkit` was `11.5` (too old for `sm_89`).
* **Fix (System + `CMakeLists.txt`):**
  1. Purged Ubuntu's old `nvidia-cuda-toolkit` (`11.5`) and installed NVIDIA's official **WSL-Ubuntu `cuda-toolkit-12-8`** into `/usr/local/cuda` *(toolkit only—never install Linux GPU drivers inside WSL2)*.
  2. Added a guardrail in **`CMakeLists.txt`** to **prefer full system `/usr/local/cuda/bin/nvcc`** first, and only fall back to Conda's `nvcc` if `targets/x86_64-linux/nvvm/bin/cicc` actually exists:
     ```cmake
     if(NOT DEFINED CMAKE_CUDA_COMPILER)
         if(EXISTS "/usr/local/cuda/bin/nvcc")
             set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "System CUDA compiler")
         elseif(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/bin/nvcc" AND EXISTS "$ENV{CONDA_PREFIX}/targets/x86_64-linux/nvvm/bin/cicc")
             set(CMAKE_CUDA_COMPILER "$ENV{CONDA_PREFIX}/bin/nvcc" CACHE FILEPATH "CUDA compiler from active Conda env")
         endif()
     endif()
     ```

---

### Error 3: TensorRT 10.7 → TensorRT 11.4 Breaking C++ API Changes
* **Symptom / Proactive Catch:** Checking `/opt/tensorrt/include/NvInfer.h` on TensorRT `11.4.0` revealed NVIDIA removed several legacy TensorRT 8/10 APIs because TensorRT 11 is **strongly typed only**:
  * Removed `NetworkDefinitionCreationFlag::kEXPLICIT_BATCH` (explicit batch is now always enabled; pass `0U`).
  * Removed `BuilderFlag::kFP16`, `BuilderFlag::kINT8`, `IBuilder::platformHasFastFp16()`, and `IBuilder::platformHasFastInt8()`.
  * Removed `nvinfer1::IInt8Calibrator`, `nvinfer1::IInt8EntropyCalibrator2`, and `IBuilderConfig::setInt8Calibrator()` (TRT 11 uses strongly-typed Q/DQ ONNX graphs instead).
* **Guardrails Added (`#if NV_TENSORRT_MAJOR < 11`):**
  * **`include/engine/trt_int8_calibrator.hpp`:** Wrapped `class Int8EntropyCalibrator2` inside `#if NV_TENSORRT_MAJOR < 11 ... #endif`.
  * **`include/engine/trt_engine.hpp`:** Guarded `build_engine_from_onnx(...)` signature—accepts `nvinfer1::IInt8Calibrator*` on TRT < 11, and takes `const EngineBuildConfig&` alone on TRT 11+.
  * **`src/engine/trt_engine.cpp`:**
    * Uses `kEXPLICIT_BATCH` on TRT < 11 and `0U` on TRT 11+.
    * Sets `kFP16` / `kINT8` / `setInt8Calibrator` on TRT < 11; prints an informational message on TRT 11+ explaining strongly-typed Q/DQ ONNX mode.
  * **`src/main.cpp`:** Guards `Int8EntropyCalibrator2` instantiation and passes `calibrator.get()` only when `NV_TENSORRT_MAJOR < 11`.
* **Result:** The **exact same C++ source files** compile cleanly on both **TensorRT 10.7 (RTX 3050)** and **TensorRT 11.4 (RTX 4050)** with zero branching or manual edits.

---

### Error 4: True FP16 Inference Under TensorRT 11.4 Strongly-Typed Mode
* **Problem:** On TensorRT 10.7, passing `BuilderFlag::kFP16` (or `trtexec --fp16`) automatically downcast an FP32 ONNX graph to FP16 on Tensor Cores. On TensorRT 11.4, `--fp16` and `kFP16` no longer exist—an FP32 ONNX graph stays FP32/TF32 unless the ONNX graph's own tensors/weights are FP16.
* **Fix (`scripts/onnx_convert_fp16.py`):**
  * Loads clean `artifacts/onnx_files/yolov8n_raw.onnx` (standard ONNX ops, so full ONNX shape inference succeeds cleanly).
  * Converts the YOLOv8n backbone/neck/head to FP16 via `onnxruntime.transformers.float16.convert_float_to_float16(..., keep_io_types=True)` (`129` FP16 initializers).
  * Keeps input `images` in **FP32** and grafts `Transpose → Slice → cxcywh→x1y1x2y2 → EfficientNMS_TRT` in **FP32**, saving `artifacts/onnx_files/yolov8n_efficient_nms_fp16.onnx`.
  * **Benefits:** Full FP16 Tensor Core speed (**`0.92 ms` / `1,085.5 FPS`** on RTX 4050), crisp FP32 bounding-box math/NMS, and **zero changes to `cuda_preprocess.cu` or `double_buffered_pipeline.hpp`**.

---

### Error 5: Negative Benchmark Latency (`Avg: -53.02 ms | Throughput: -18.9 FPS`)
* **Symptom:** The first RTX 4050 WSL2 C++ benchmark run printed `Avg: -53.02 ms` and `Throughput: -18.9 FPS`.
* **Root Cause:** `src/main.cpp` used `std::chrono::high_resolution_clock::now()`. On GCC's `libstdc++`, `high_resolution_clock` is aliased to `system_clock` (wall-clock time). Mid-benchmark, WSL2's time sync with Windows stepped the system clock backwards by ~11 seconds, making one frame's `t1 - t0` deeply negative and corrupting the mean.
* **Fix (`src/main.cpp`):** Replaced `std::chrono::high_resolution_clock` with **`std::chrono::steady_clock`**, which is strictly monotonic and guaranteed never to jump backwards.

---

### Error 6: Misleading WSL2 C++ Loop Throughput (`268.6 FPS`) vs. Pure GPU Speed (`1,085.5 FPS`)
* **Observation:** On RTX 4050 WSL2, `trtexec` measured **`0.92 ms` (`1,085.5 FPS`, 1.90× faster than RTX 3050)** and NVDEC H.265 measured **`519.2 FPS` (`1.93 ms`, +17.5% faster than RTX 3050)**, yet `tensorrt_engine_runner` measured `3.72 ms` (`268.6 FPS`) vs. `1.90 ms` (`526.3 FPS`) on native Linux RTX 3050.
* **Root Cause:** `tensorrt_engine_runner` copies synthetic `6.22 MB` 1080p frames from CPU RAM → GPU VRAM every iteration (`cudaMemcpyAsync` + `cudaStreamSynchronize`). Under WSL2's paravirtualized Windows **WDDM driver (`/dev/dxg`)**, crossing the VM boundary adds **`~2.8 ms`/frame** compared to bare-metal Linux PCIe DMA.
* **Takeaway:** Always verify raw GPU compute with `trtexec` separately from Host→Device copy overhead, and keep production video frames inside GPU VRAM via zero-copy NVDEC (Phase 2).

---

## 3. Cross-Laptop Portability Architecture (Single Git Repo)

To make `git pull` + build work seamlessly across both laptops without overwriting local paths or editing files:

1. **`CMakeLists.txt` (Build Recipe + Auto-Detection):**
   * Prefers full system `/usr/local/cuda/bin/nvcc` (falls back to Conda `nvcc` only if `cicc` is present).
   * Auto-detects local GPU compute capability via `nvidia-smi --query-gpu=compute_cap` (`86` on RTX 3050, `89` on RTX 4050; fallback `"86;89"`).
   * Searches TensorRT headers/libs across `TENSORRT_DIR`, `/opt/tensorrt`, Conda, and `/usr`, supporting both `libnvinfer.so.10` and `libnvinfer.so.11`, and fails early with a clear diagnostic message if any piece is missing.
   * Sets `BUILD_RPATH` / `INSTALL_RPATH` so `./build/tensorrt_engine_runner` finds `libnvinfer` and `libcudart` automatically without manual `LD_LIBRARY_PATH`.
2. **`CMakePresets.json` (Shared Profiles):**
   * `auto` — default auto-detected Release build.
   * `rtx3050` — pins `gcc-13` / `g++-13`, `sm_86`, `/opt/tensorrt` (solves Debian 13's GCC 14 vs `nvcc` GCC 13 linker mismatch).
   * `rtx4050` — pins `sm_89` for RTX 4050 WSL2.
3. **`scripts/build.sh` (One-Command Launcher):**
   * Sources optional git-ignored `.env.local` (for per-machine overrides like `TENSORRT_DIR=/custom/path`).
   * Automatically selects `rtx3050` if host `g++ >= 14` and `g++-13` exists (Debian 13), otherwise `auto`.
   * Runs `cmake --preset <preset>` and `cmake --build --preset <preset> -j$(nproc)`.
4. **`.gitignore` (Machine-Local Isolation):**
   * Ignores `build/`, `*.onnx`, `*.engine`, `*.cache`, `CMakeUserPresets.json`, and `.env.local` so neither laptop's compiled binaries or local SDK paths ever conflict in Git.

---

## 4. Complete File Change Inventory

| File | Status | Purpose / Guardrail Added |
| :--- | :--- | :--- |
| `CMakeLists.txt` | Modified | Prefer `/usr/local/cuda/bin/nvcc`, `CUDA 17` dialect, auto-detect GPU `sm_XX`, TensorRT 10/11 library search + fatal error diagnostics, `RPATH` embedding |
| `CMakePresets.json` | Added | Portable `auto`, `rtx3050`, and `rtx4050` CMake presets |
| `scripts/build.sh` | Added | Auto-detecting one-command build wrapper for both laptops |
| `scripts/onnx_convert_fp16.py` | Added | FP16 ONNX body conversion (`keep_io_types=True`) + FP32 `EfficientNMS_TRT` grafting for TRT 11+ |
| `include/engine/trt_int8_calibrator.hpp` | Modified | `#if NV_TENSORRT_MAJOR < 11` guardrail around `Int8EntropyCalibrator2` |
| `include/engine/trt_engine.hpp` | Modified | `#if NV_TENSORRT_MAJOR < 11` guardrail on `build_engine_from_onnx` signature |
| `src/engine/trt_engine.cpp` | Modified | `#if NV_TENSORRT_MAJOR < 11` guards for `kEXPLICIT_BATCH`→`0U`, `kFP16`/`kINT8`, and calibrator |
| `src/main.cpp` | Modified | `#if NV_TENSORRT_MAJOR < 11` calibrator guard + `high_resolution_clock` → `steady_clock` fix |
| `.gitignore` | Modified | Added `CMakeUserPresets.json` and `.env.local` |
| `artifacts/docs/phase_completion/phase1_benchmark_commands_playbook.md` | Modified | Filled RTX 4050 scoreboard (`1,085.5 FPS` FP16, `519.2 FPS` NVDEC H.265) + Section 7 TRT 11 commands |
| `artifacts/docs/phase_completion/phase1_benchmark_and_systems_deep_dive.md` | Modified | Added Section 7 cross-GPU/cross-OS systems study |

---

## 5. Quick C++/CUDA/TensorRT Debugging Checklist

1. **Read the *first* error, not the last:** `CUDA_ARCHITECTURES is empty` was just fallout from `CUDA compiler identification is unknown`.
2. **Always check `build/CMakeFiles/CMakeError.log`:** Exit code `127` = missing executable (`cicc`, `ptxas`), exit code `1` = compiler/header/flag error.
3. **Verify what's installed vs. what's on `PATH`:** Compare `which nvcc`, `nvidia-smi` (driver max CUDA), and `conda list | grep cuda`.
4. **Inspect SDK headers directly when crossing major versions:** `grep` inside `/opt/tensorrt/include/NvInfer.h` to verify removed/renamed enums (`BuilderFlag`, `NetworkDefinitionCreationFlag`).
5. **Always benchmark with `std::chrono::steady_clock`** (never `high_resolution_clock`/`system_clock`) and always separate pure GPU compute (`trtexec`) from Host→Device copy overhead.
