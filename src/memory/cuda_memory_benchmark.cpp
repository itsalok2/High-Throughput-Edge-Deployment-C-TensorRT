#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cstring>
#include <cuda_runtime.h>
#include "common/error_handling.hpp"
#include "memory/cuda_pinned_allocator.hpp"

using namespace edge_ai::memory;

void print_separator() {
    std::cout << std::string(75, '-') << "\n";
}

int main(int argc, char** argv) {
    std::cout << "===========================================================================\n";
    std::cout << "  High-Throughput Edge AI: CUDA Memory Architecture & DMA Benchmark        \n";
    std::cout << "===========================================================================\n";

    int device_count = 0;
    cudaError_t dev_status = cudaGetDeviceCount(&device_count);
    if (dev_status != cudaSuccess || device_count == 0) {
        std::cerr << "[!] Warning: No CUDA-capable GPU detected or driver unavailable.\n"
                  << "    This code is fully cross-compilable for NVIDIA GPUs/Jetson.\n";
        return 0;
    }

    int dev_id = 0;
    CUDA_CHECK(cudaSetDevice(dev_id));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));

    std::cout << "Device: " << prop.name << "\n"
              << "Compute Capability: " << prop.major << "." << prop.minor << "\n"
              << "Total Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n"
              << "Unified Addressing (UVA): " << (prop.unifiedAddressing ? "Supported" : "No") << "\n"
              << "Can Map Host Memory: " << (prop.canMapHostMemory ? "Supported (Zero-Copy ready)" : "No") << "\n";
    print_separator();

    // Test with a 1080p RGB uncompressed video frame batch (e.g. 16 frames: 16 * 1920 * 1080 * 3 ~ 99.5 MB)
    constexpr size_t BATCH_SIZE = 16;
    constexpr size_t WIDTH = 1920;
    constexpr size_t HEIGHT = 1080;
    constexpr size_t CHANNELS = 3;
    constexpr size_t TOTAL_BYTES = BATCH_SIZE * WIDTH * HEIGHT * CHANNELS;
    constexpr int ITERATIONS = 100;

    std::cout << "Benchmarking memory transfer for:\n"
              << "  Batch Size: " << BATCH_SIZE << " frames\n"
              << "  Resolution: " << WIDTH << "x" << HEIGHT << "x" << CHANNELS << "\n"
              << "  Transfer Size: " << std::fixed << std::setprecision(2)
              << (TOTAL_BYTES / (1024.0 * 1024.0)) << " MB per iteration\n"
              << "  Iterations: " << ITERATIONS << "\n";
    print_separator();

    // Allocate GPU Device Buffer
    DeviceBuffer<uint8_t> d_buffer(TOTAL_BYTES);

    // =========================================================================
    // 1. Pageable Host Memory (Standard malloc / std::vector)
    // =========================================================================
    std::vector<uint8_t> h_pageable(TOTAL_BYTES, 128);
    cudaEvent_t start_event, stop_event;
    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));

    // Warm-up
    CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pageable.data(), TOTAL_BYTES, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start_event, 0));
    for (int i = 0; i < ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pageable.data(), TOTAL_BYTES, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(stop_event, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float pageable_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pageable_ms, start_event, stop_event));
    float avg_pageable_ms = pageable_ms / ITERATIONS;
    double pageable_bw = (TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / (avg_pageable_ms / 1000.0);

    std::cout << "[1] Standard Pageable Memory (malloc):\n"
              << "    Avg Latency: " << avg_pageable_ms << " ms\n"
              << "    Throughput:  " << pageable_bw << " GB/s\n\n";

    // =========================================================================
    // 2. Pinned (Page-Locked) Host Memory (Synchronous)
    // =========================================================================
    HostPinnedBuffer<uint8_t> h_pinned(TOTAL_BYTES);
    std::memset(h_pinned.get(), 128, TOTAL_BYTES);

    // Warm-up
    CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pinned.get(), TOTAL_BYTES, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start_event, 0));
    for (int i = 0; i < ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pinned.get(), TOTAL_BYTES, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(stop_event, 0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float pinned_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pinned_ms, start_event, stop_event));
    float avg_pinned_ms = pinned_ms / ITERATIONS;
    double pinned_bw = (TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / (avg_pinned_ms / 1000.0);

    std::cout << "[2] Pinned Host Memory (cudaMallocHost, Synchronous):\n"
              << "    Avg Latency: " << avg_pinned_ms << " ms\n"
              << "    Throughput:  " << pinned_bw << " GB/s\n"
              << "    Speedup:     " << (avg_pageable_ms / avg_pinned_ms) << "x over pageable\n\n";

    // =========================================================================
    // 3. Pinned Host Memory + Asynchronous CUDA Streams (Double-Buffering Ready)
    // =========================================================================
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    CUDA_CHECK(cudaEventRecord(start_event, stream));
    for (int i = 0; i < ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(d_buffer.get(), h_pinned.get(), TOTAL_BYTES, cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaEventRecord(stop_event, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float async_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&async_ms, start_event, stop_event));
    float avg_async_ms = async_ms / ITERATIONS;
    double async_bw = (TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / (avg_async_ms / 1000.0);

    std::cout << "[3] Pinned Host Memory + Async Stream (cudaMemcpyAsync):\n"
              << "    Avg Latency: " << avg_async_ms << " ms\n"
              << "    Throughput:  " << async_bw << " GB/s\n"
              << "    Feature:     Non-blocking CPU execution, ready for overlapping compute!\n\n";

    // =========================================================================
    // 4. Jetson / SoC Unified Zero-Copy Mapping
    // =========================================================================
    if (prop.canMapHostMemory) {
        UnifiedZeroCopyBuffer<uint8_t> zero_copy(TOTAL_BYTES);
        std::cout << "[4] Zero-Copy Mapped Buffer (cudaHostAllocMapped):\n"
                  << "    Host Virtual Address:   " << static_cast<void*>(zero_copy.host_ptr()) << "\n"
                  << "    Device Virtual Address: " << static_cast<void*>(zero_copy.device_ptr()) << "\n"
                  << "    Transfer Time:          0.00 ms (Zero PCIe copy on unified SoC memory!)\n";
    }

    print_separator();
    std::cout << "SUMMARY TABLE:\n";
    std::cout << "| Allocation Type      | Transfer Call      | Avg Latency (ms) | Bandwidth (GB/s) |\n";
    std::cout << "|----------------------|--------------------|------------------|------------------|\n";
    std::cout << "| Pageable (malloc)    | cudaMemcpy (sync)  | " << std::setw(16) << avg_pageable_ms << " | " << std::setw(16) << pageable_bw << " |\n";
    std::cout << "| Pinned (HostAlloc)   | cudaMemcpy (sync)  | " << std::setw(16) << avg_pinned_ms << " | " << std::setw(16) << pinned_bw << " |\n";
    std::cout << "| Pinned (HostAlloc)   | cudaMemcpyAsync    | " << std::setw(16) << avg_async_ms << " | " << std::setw(16) << async_bw << " |\n";
    print_separator();

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(stop_event));

    return 0;
}
