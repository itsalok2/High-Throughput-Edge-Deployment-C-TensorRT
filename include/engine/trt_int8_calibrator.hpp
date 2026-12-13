/*
INT8 shrinks weights/activations from 32-bit float to 8-bit integers (2× faster, ~65% less VRAM). 
To avoid accuracy drops, TensorRT runs a small set of sample images through the network and 
uses KL-divergence (IInt8EntropyCalibrator2) to pick the best clipping scale for each layer—then saves 
that lookup table to a cache file so you only calibrate once.
*/

#pragma once 

#include <cstddef>
#include <driver_types.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string> 
#include <NvInfer.h>
#include <cuda_runtime.h>
#include "common/error_handling.hpp"
#include "memory/cuda_pinned_allocator.hpp"

namespace edge_ai::engine {

#if NV_TENSORRT_MAJOR < 11

class Int8EntropyCalibrator2: public nvinfer1::IInt8EntropyCalibrator2 {
public:
    Int8EntropyCalibrator2(
        int batch_size, int width, int height, int channels,
        const std::vector<std::string>& image_paths,
        const std::string& cache_file_path,
        bool read_cache = true
    ) : batch_size_(batch_size), width_(width), height_(height), channels_(channels),
        image_paths_(image_paths), cache_file_path_(cache_file_path), read_cache_(read_cache),
        current_batch_index_(0)
    {
        single_image_volume_ = static_cast<size_t>(channels) * height * width;
        batch_volume_ = static_cast<size_t>(batch_size) * single_image_volume_;
        batch_bytes_ = batch_volume_ * sizeof(float); /*TensorRT feeds calibration images as FP32 (4 bytes per float).*/

        CUDA_CHECK(cudaMalloc(&device_input_buffer_, batch_bytes_));
        host_batch_buffer_.resize(batch_volume_);
    }

    ~Int8EntropyCalibrator2() override {
        if (device_input_buffer_) {
            cudaFree(device_input_buffer_);
            device_input_buffer_ = nullptr;
        }
    }

    int getBatchSize() const noexcept override {
        return batch_size_;
    }

    bool getBatch(void* bindings[], const char* names[], int nbBindings) noexcept override {
        if (current_batch_index_ + batch_size_ > static_cast<int>(image_paths_.size())) {
            return false; // no more batches left
        }

        // copy preprocessed host batch to gpu 
        cudaError_t status = cudaMemcpy(
            device_input_buffer_, host_batch_buffer_.data(), batch_bytes_, cudaMemcpyHostToDevice
        );
        if (status != cudaSuccess) return false;

        bindings[0] = device_input_buffer_;
        current_batch_index_ += batch_size_;
        return true;
    }

    const void* readCalibrationCache(size_t& length) noexcept override {
        calibration_cache_.clear();
        std::ifstream input(cache_file_path_, std::ios::binary | std::ios::ate);
        if (read_cache_ && input.is_open()) {
            size_t size = input.tellg();
            input.seekg(0,std::ios::beg);
            calibration_cache_.resize(size);
            input.read(calibration_cache_.data(), size);
            length = calibration_cache_.size();
            return calibration_cache_.data();
        }
        length = 0;
        return nullptr;
    }

    void writeCalibrationCache(const void* ptr, size_t length) noexcept override {
        std::ofstream output(cache_file_path_, std::ios::binary);
        if (output.is_open()) {
            output.write(reinterpret_cast<const char*>(ptr), length);
        }
    }

private:
    int batch_size_,width_,height_,channels_;
    size_t single_image_volume_, batch_volume_, batch_bytes_;
    std::vector<std::string> image_paths_;
    std::string cache_file_path_;
    bool read_cache_;
    int current_batch_index_;

    void* device_input_buffer_{nullptr};
    std::vector<float,memory::CudaPinnedAllocator<float>> host_batch_buffer_;
    std::vector<char> calibration_cache_;
};

#endif // NV_TENSORRT_MAJOR < 11

}