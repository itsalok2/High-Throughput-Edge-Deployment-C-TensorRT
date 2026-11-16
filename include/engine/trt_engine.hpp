#pragma once

#include <string>
#include <vector>
#include <memory>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include "engine/trt_logger.hpp"

namespace edge_ai::engine {

/**
 * @brief Configuration settings for building and optimizing a TensorRT engine.
 */
struct EngineBuildConfig {
    std::string onnx_path;
    std::string engine_output_path;
    bool enable_fp16{true};
    bool enable_int8{false};
    size_t workspace_size_bytes{1ULL << 30}; // 1 GB workspace

    // Dynamic batch profile
    std::string input_tensor_name{"images"};
    int min_batch{1};
    int opt_batch{1};
    int max_batch{4};
    int input_channels{3};
    int input_height{640};
    int input_width{640};
};

/**
 * @brief Tensor descriptor metadata extracted from deserialized TensorRT engine.
 */
struct TensorInfo {
    std::string name;
    bool is_input;
    nvinfer1::DataType dtype;
    nvinfer1::Dims dims;
    size_t volume;
    size_t size_bytes;
};

/**
 * @brief High-throughput production TensorRT Engine wrapper.
 * Compatible with modern TensorRT 8.6+ and 10.x V3 APIs.
 */
class TensorRTEngine {
public:
    explicit TensorRTEngine(nvinfer1::ILogger::Severity min_log_severity = nvinfer1::ILogger::Severity::kINFO);
    ~TensorRTEngine();

    // Disable copy semantics
    TensorRTEngine(const TensorRTEngine&) = delete;
    TensorRTEngine& operator=(const TensorRTEngine&) = delete;

    /**
     * @brief Parses an ONNX model, applies TensorRT graph optimization passes,
     *        selects fastest CUDA kernel tactics, and serializes the engine plan to disk.
     */
    bool build_engine_from_onnx(const EngineBuildConfig& config, nvinfer1::IInt8Calibrator* calibrator = nullptr);

    /**
     * @brief Deserializes and loads a pre-compiled .engine plan file from disk.
     */
    bool load_engine(const std::string& engine_path);

    /**
     * @brief Sets dynamic input dimensions (e.g. batch size) for current inference execution.
     */
    bool set_input_dimensions(const std::string& tensor_name, const nvinfer1::Dims& dims);

    /**
     * @brief Binds device memory buffer address to a specific named tensor.
     */
    bool set_tensor_address(const std::string& tensor_name, void* device_ptr);

    /**
     * @brief Enqueues asynchronous inference execution on the specified CUDA stream.
     */
    bool enqueue_async(cudaStream_t stream);

    /**
     * @brief Inspects engine tensor bindings and metadata.
     */
    [[nodiscard]] const std::vector<TensorInfo>& get_tensors() const { return tensors_; }
    [[nodiscard]] const TensorInfo* get_tensor_info(const std::string& name) const;

private:
    void inspect_tensors();

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_{nullptr};
    std::unique_ptr<nvinfer1::ICudaEngine> engine_{nullptr};
    std::unique_ptr<nvinfer1::IExecutionContext> context_{nullptr};
    std::vector<TensorInfo> tensors_;
};

} // namespace edge_ai::engine
