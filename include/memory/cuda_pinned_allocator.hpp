#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <cuda_runtime.h>
#include "common/error_handling.hpp"

namespace edge_ai::memory {

/**
 * @brief STL-compatible allocator that allocates page-locked (pinned) host memory.
 * 
 * Standard heap allocations (malloc / new) allocate pageable memory. When transferring
 * pageable memory to the GPU via PCIe, the CUDA driver must first synchronously copy
 * the data to an internal pinned staging buffer before executing DMA.
 * 
 * By allocating directly with cudaMallocHost (or cudaHostAlloc), physical OS pages are locked,
 * enabling direct DMA transfer and genuine concurrency via cudaMemcpyAsync on CUDA streams.
 */
template <typename T>
class CudaPinnedAllocator {
public:
    using value_type = T;
    using pointer = T*;
    using const_pointer = const T*;
    using reference = T&;
    using const_reference = const T&;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;

    template <typename U>
    struct rebind {
        using other = CudaPinnedAllocator<U>;
    };

    CudaPinnedAllocator() noexcept = default;
    ~CudaPinnedAllocator() noexcept = default;

    template <typename U>
    CudaPinnedAllocator(const CudaPinnedAllocator<U>&) noexcept {}

    [[nodiscard]] pointer allocate(size_type n) {
        if (n == 0) return nullptr;
        if (n > std::numeric_limits<size_type>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }

        void* ptr = nullptr;
        // Allocate page-locked host memory accessible by device
        cudaError_t status = cudaMallocHost(&ptr, n * sizeof(T));
        if (status != cudaSuccess) {
            throw std::bad_alloc();
        }
        return static_cast<pointer>(ptr);
    }

    void deallocate(pointer p, size_type) noexcept {
        if (p) {
            cudaFreeHost(p);
        }
    }

    template <typename U, typename... Args>
    void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }

    template <typename U>
    void destroy(U* p) noexcept {
        p->~U();
    }
};

template <typename T, typename U>
bool operator==(const CudaPinnedAllocator<T>&, const CudaPinnedAllocator<U>&) noexcept {
    return true;
}

template <typename T, typename U>
bool operator!=(const CudaPinnedAllocator<T>&, const CudaPinnedAllocator<U>&) noexcept {
    return false;
}

/**
 * @brief RAII wrapper for GPU Device Memory (VRAM) allocated via cudaMalloc.
 */
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t count = 0)
        : data_(nullptr), count_(count), capacity_bytes_(count * sizeof(T)) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), capacity_bytes_));
        }
    }

    ~DeviceBuffer() {
        reset();
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : data_(other.data_), count_(other.count_), capacity_bytes_(other.capacity_bytes_) {
        other.data_ = nullptr;
        other.count_ = 0;
        other.capacity_bytes_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            count_ = other.count_;
            capacity_bytes_ = other.capacity_bytes_;
            other.data_ = nullptr;
            other.count_ = 0;
            other.capacity_bytes_ = 0;
        }
        return *this;
    }

    void resize(size_t new_count) {
        if (new_count * sizeof(T) > capacity_bytes_) {
            reset();
            count_ = new_count;
            capacity_bytes_ = count_ * sizeof(T);
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_), capacity_bytes_));
        } else {
            count_ = new_count;
        }
    }

    void reset() noexcept {
        if (data_) {
            cudaFree(data_);
            data_ = nullptr;
        }
        count_ = 0;
        capacity_bytes_ = 0;
    }

    [[nodiscard]] T* get() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* data_{nullptr};
    size_t count_{0};
    size_t capacity_bytes_{0};
};

/**
 * @brief RAII wrapper for Pinned (Page-Locked) Host Memory allocated via cudaMallocHost.
 */
template <typename T>
class HostPinnedBuffer {
public:
    explicit HostPinnedBuffer(size_t count = 0)
        : data_(nullptr), count_(count), capacity_bytes_(count * sizeof(T)) {
        if (count_ > 0) {
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&data_), capacity_bytes_));
        }
    }

    ~HostPinnedBuffer() {
        reset();
    }

    HostPinnedBuffer(const HostPinnedBuffer&) = delete;
    HostPinnedBuffer& operator=(const HostPinnedBuffer&) = delete;

    HostPinnedBuffer(HostPinnedBuffer&& other) noexcept
        : data_(other.data_), count_(other.count_), capacity_bytes_(other.capacity_bytes_) {
        other.data_ = nullptr;
        other.count_ = 0;
        other.capacity_bytes_ = 0;
    }

    HostPinnedBuffer& operator=(HostPinnedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            count_ = other.count_;
            capacity_bytes_ = other.capacity_bytes_;
            other.data_ = nullptr;
            other.count_ = 0;
            other.capacity_bytes_ = 0;
        }
        return *this;
    }

    void resize(size_t new_count) {
        if (new_count * sizeof(T) > capacity_bytes_) {
            reset();
            count_ = new_count;
            capacity_bytes_ = count_ * sizeof(T);
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&data_), capacity_bytes_));
        } else {
            count_ = new_count;
        }
    }

    void reset() noexcept {
        if (data_) {
            cudaFreeHost(data_);
            data_ = nullptr;
        }
        count_ = 0;
        capacity_bytes_ = 0;
    }

    [[nodiscard]] T* get() const noexcept { return data_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return count_ * sizeof(T); }
    T& operator[](size_t idx) { return data_[idx]; }
    const T& operator[](size_t idx) const { return data_[idx]; }

private:
    T* data_{nullptr};
    size_t count_{0};
    size_t capacity_bytes_{0};
};

/**
 * @brief Zero-Copy Mapped Buffer for Unified Memory / Embedded Edge SoC (e.g. NVIDIA Jetson).
 * 
 * On unified memory systems like Jetson Orin/Xavier, CPU and iGPU share physical LPDDR DRAM.
 * Allocating with cudaHostAllocMapped maps host virtual addresses directly into the GPU MMU.
 * Using cudaHostGetDevicePointer gives a device pointer to the SAME physical memory,
 * achieving true zero-copy without PCIe transfers!
 */
template <typename T>
class UnifiedZeroCopyBuffer {
public:
    explicit UnifiedZeroCopyBuffer(size_t count = 0)
        : host_ptr_(nullptr), dev_ptr_(nullptr), count_(count) {
        if (count > 0) {
            // cudaHostAllocMapped: Maps allocation into CUDA device address space
            // cudaHostAllocPortable: Allocation is portable across all CUDA contexts
            unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_ptr_), count * sizeof(T), flags));
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_ptr_), host_ptr_, 0));
        }
    }

    ~UnifiedZeroCopyBuffer() {
        if (host_ptr_) {
            cudaFreeHost(host_ptr_);
            host_ptr_ = nullptr;
            dev_ptr_ = nullptr;
        }
    }

    UnifiedZeroCopyBuffer(const UnifiedZeroCopyBuffer&) = delete;
    UnifiedZeroCopyBuffer& operator=(const UnifiedZeroCopyBuffer&) = delete;

    UnifiedZeroCopyBuffer(UnifiedZeroCopyBuffer&& other) noexcept
        : host_ptr_(other.host_ptr_), dev_ptr_(other.dev_ptr_), count_(other.count_) {
        other.host_ptr_ = nullptr;
        other.dev_ptr_ = nullptr;
        other.count_ = 0;
    }

    [[nodiscard]] T* host_ptr() const noexcept { return host_ptr_; }
    [[nodiscard]] T* device_ptr() const noexcept { return dev_ptr_; }
    [[nodiscard]] size_t size() const noexcept { return count_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* host_ptr_{nullptr};
    T* dev_ptr_{nullptr};
    size_t count_{0};
};

} // namespace edge_ai::memory
