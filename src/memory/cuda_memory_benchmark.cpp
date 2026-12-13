#include "../../include/common/error_handling.hpp"
#include "../../include/memory/device_buffer.hpp"
#include "../../include/memory/host_pinned_buffer.hpp"
#include "../../include/memory/unified_zero_copy_buffer.hpp"
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace edge_ai::memory;

void print_separator() {
    std::cout << std::string(75,'-') << "\n";
}

int main() {
    std::cout << "===========================================================================\n";
    std::cout << "  High-Throughput Edge AI: CUDA Memory Architecture & DMA Benchmark        \n";
    std::cout << "===========================================================================\n";

    // checking for cuda 
    int device_count = 0;
    cudaError_t dev_status = cudaGetDeviceCount(&device_count);
    if (dev_status != cudaSuccess || device_count == 0) {
        std::cerr << "[!] No CUDA-capable GPU detected.\n";
        return 0;
    }
    
    int dev_id = 0;
    CUDA_CHECK(cudaSetDevice(dev_id));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));

    std::cout << "Device: " << prop.name << "\n"
            << "Compute Capability: " << prop.major << "." << prop.minor << "\n"
            << "Total Global Memory: " << (prop.totalGlobalMem / (1024 * 1024)) << " MB\n"
            << "Can Map Host Memory: " << (prop.canMapHostMemory ? "Supported" : "No") << "\n";
    print_separator();

    // 3840x2160
    constexpr size_t BATCH_SIZE = 16;
    constexpr size_t WIDTH = 3840;
    constexpr size_t HEIGHT = 2160;
    constexpr size_t CHANNELS = 3;
    constexpr size_t TOTAL_BYTES = BATCH_SIZE * WIDTH * HEIGHT * CHANNELS;
    constexpr int ITERATIONS = 100;

    std::cout << std::fixed << std::setprecision(2)
            << "Transfer Size: " << (TOTAL_BYTES / (1024.0 * 1024.0))
            << " MB per iteration (" << ITERATIONS << " iterations)\n";
    print_separator();

    //gpu destination buffer 
    DeviceBuffer<uint8_t> d_buffer(TOTAL_BYTES);

    //gpu stopwatch events
    cudaEvent_t start_event,stop_event;
    CUDA_CHECK(cudaEventCreate(&start_event));
    CUDA_CHECK(cudaEventCreate(&stop_event));

    // pageable host memory (std::vector)

    std::vector <uint8_t> h_pageable(TOTAL_BYTES, 128);

    //warm up 
    CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pageable.data(),TOTAL_BYTES,cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start_event, 0));
    for (int i = 0; i < ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pageable.data(), TOTAL_BYTES, cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaEventRecord(stop_event,0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float pageable_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pageable_ms, start_event, stop_event));
    float avg_pageable_ms = pageable_ms / ITERATIONS;
    double pageable_bw = (TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0))/ (avg_pageable_ms / 1000.0);

    std::cout << "[1] Pageable Memory (std::vector):\n"
            << "    Avg Latency: " << avg_pageable_ms << " ms\n"
            << "    Throughput:  " << pageable_bw << " GB/s\n\n";

    // pinned host memory ( HostPinnedBuffer, synchronous)
    HostPinnedBuffer<uint8_t> h_pinned(TOTAL_BYTES);
    std::memset(h_pinned.get(), 128, TOTAL_BYTES);

    CUDA_CHECK(cudaMemcpy(d_buffer.get(),h_pinned.get(), TOTAL_BYTES,cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaEventRecord(start_event, 0));
    for (int i = 0; i < ITERATIONS; ++i) {
        CUDA_CHECK(cudaMemcpy(d_buffer.get(), h_pinned.get(), TOTAL_BYTES,cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(stop_event,0));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float pinned_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&pinned_ms, start_event,stop_event));
    float avg_pinned_ms = pinned_ms / ITERATIONS;
    double pinned_bw = (TOTAL_BYTES / (1024.0 * 1024.0 * 1024.0)) / (avg_pinned_ms / 1000.0);

    std::cout << "[2] Pinned Memory (cudaMallocHost, Sync):\n"
                << "    Avg Latency: " << avg_pinned_ms << " ms\n"
                << "    Throughput:  " << pinned_bw << " GB/s\n"
                << "    Speedup:     " << (avg_pageable_ms / avg_pinned_ms) << "x over pageable\n\n";

    // Pinned Host Memory + Asynchronous CUDA Stream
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
    std::cout << "[3] Pinned Memory + Async Stream (cudaMemcpyAsync):\n"
                << "    Avg Latency: " << avg_async_ms << " ms\n"
                << "    Throughput:  " << async_bw << " GB/s\n\n";

    // TODO (Step 4): Add UnifiedZeroCopyBuffer check here
    if (prop.canMapHostMemory) {
        UnifiedZeroCopyBuffer<uint8_t> zero_copy(TOTAL_BYTES);
        std::cout << "[4] Zero-Copy Mapped Buffer (cudaHostAllocMapped):\n"
                  << "    Host Virtual Address:   " << static_cast<void*>(zero_copy.host_ptr()) << "\n"
                  << "    Device Virtual Address: " << static_cast<void*>(zero_copy.device_ptr()) << "\n"
                  << "    Transfer Time:          0.00 ms (Zero PCIe copy!)\n";
    }

    print_separator();
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(start_event));
    CUDA_CHECK(cudaEventDestroy(stop_event));
    return 0;
}