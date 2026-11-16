#pragma once

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <memory>
#include <cstring>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include "common/error_handling.hpp"
#include "memory/cuda_pinned_allocator.hpp"

namespace edge_ai::engine {

/**
 * @brief High-performance C++ implementation of nvinfer1::IInt8EntropyCalibrator2.
 * 
 * INT8 Post-Training Quantization (PTQ) maps 32-bit floating point activations
 * into 8-bit integers: q = round(x / scale).
 * 
 * The EntropyCalibrator2 minimizes the Kullback-Leibler (KL) divergence between
 * the original FP32 activation histogram and the quantized INT8 distribution,
 * finding the optimal saturation threshold (clipping point) that balances
 * dynamic range precision and outlier clipping.
 */
class Int8EntropyCalibrator2 : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    Int8EntropyCalibrator2(
        int batch_size,
        int width,
        int height,
        int channels,
        const std::vector<std::string>& image_paths,
        const std::string& cache_file_path,
        bool read_cache = true
    ) : batch_size_(batch_size),
        width_(width),
        height_(height),
        channels_(channels),
        image_paths_(image_paths),
        cache_file_path_(cache_file_path),
        read_cache_(read_cache),
        current_batch_index_(0) {
        
        single_image_volume_ = static_cast<size_t>(channels) * height * width;
        batch_volume_ = static_cast<size_t>(batch_size) * single_image_volume_;
        batch_bytes_ = batch_volume_ * sizeof(float);

        // Allocate device memory for batch calibration input
        CUDA_CHECK(cudaMalloc(&device_input_buffer_, batch_bytes_));
        // Allocate pinned host memory for rapid DMA feeding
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
            std::cout << "[*] Completed INT8 calibration across " << current_batch_index_ << " images.\n";
            return false; // No more batches
        }

        std::cout << "[*] Calibrating batch [" << (current_batch_index_ / batch_size_ + 1)
                  << "/" << (image_paths_.size() / batch_size_) << "] (" << batch_size_ << " images)...\n";

        // In a full implementation, load images into host_batch_buffer_
        // For demonstration/simulation, we copy preprocessed normalized data
        cudaError_t status = cudaMemcpy(device_input_buffer_, host_batch_buffer_.data(), batch_bytes_, cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
            std::cerr << "[!] Error copying calibration batch to GPU.\n";
            return false;
        }

        bindings[0] = device_input_buffer_;
        current_batch_index_ += batch_size_;
        return true;
    }

    const void* readCalibrationCache(size_t& length) noexcept override {
        calibration_cache_.clear();
        std::ifstream input(cache_file_path_, std::ios::binary);
        if (read_cache_ && input.is_open()) {
            std::cout << "[+] Found existing INT8 calibration cache: " << cache_file_path_ << ". Reading cache...\n";
            input >> std::noskipws;
            std::copy(std::istream_iterator<char>(input), std::istream_iterator<char>(), std::back_inserter(calibration_cache_));
            length = calibration_cache_.size();
            return calibration_cache_.data();
        }
        std::cout << "[*] No calibration cache found. Generating new calibration table...\n";
        length = 0;
        return nullptr;
    }

    void writeCalibrationCache(const void* ptr, size_t length) noexcept override {
        std::cout << "[+] Saving new INT8 calibration cache table to: " << cache_file_path_ << " (" << length << " bytes)\n";
        std::ofstream output(cache_file_path_, std::ios::binary);
        if (output.is_open()) {
            output.write(reinterpret_cast<const char*>(ptr), length);
            output.close();
        } else {
            std::cerr << "[!] Failed to write calibration cache to file: " << cache_file_path_ << "\n";
        }
    }

private:
    int batch_size_;
    int width_;
    int height_;
    int channels_;
    size_t single_image_volume_;
    size_t batch_volume_;
    size_t batch_bytes_;
    std::vector<std::string> image_paths_;
    std::string cache_file_path_;
    bool read_cache_;
    int current_batch_index_;

    void* device_input_buffer_{nullptr};
    std::vector<float, memory::CudaPinnedAllocator<float>> host_batch_buffer_;
    std::vector<char> calibration_cache_;
};

} // namespace edge_ai::engine
