#include "engine/trt_engine.hpp"
#include <fstream>
#include <iostream>
#include <numeric>

namespace edge_ai::engine {

static size_t get_element_size(nvinfer1::DataType dtype) {
    switch (dtype) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kINT8:  return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kBOOL:  return 1;
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kINT64: return 8;
#endif
        default: return 4;
    }
}

static size_t calculate_volume(const nvinfer1::Dims& dims) {
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] < 0) continue; // Dynamic dimension
        vol *= dims.d[i];
    }
    return vol;
}

TensorRTEngine::TensorRTEngine(nvinfer1::ILogger::Severity min_log_severity)
    : logger_(min_log_severity) {}

TensorRTEngine::~TensorRTEngine() = default;

bool TensorRTEngine::build_engine_from_onnx(
    const EngineBuildConfig& config,
    nvinfer1::IInt8Calibrator* calibrator
) {
    std::cout << "[*] Creating TensorRT Builder...\n";
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger_));
    if (!builder) {
        std::cerr << "[!] Failed to create TensorRT IBuilder.\n";
        return false;
    }

    const auto explicit_batch = 1U << static_cast<uint32_t>(nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(explicit_batch));
    if (!network) {
        std::cerr << "[!] Failed to create INetworkDefinition.\n";
        return false;
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger_));
    if (!parser) {
        std::cerr << "[!] Failed to create nvonnxparser.\n";
        return false;
    }

    std::cout << "[*] Parsing ONNX file: " << config.onnx_path << "\n";
    if (!parser->parseFromFile(config.onnx_path.c_str(), static_cast<int>(logger_.Severity::kWARNING))) {
        std::cerr << "[!] Failed to parse ONNX file. Parser errors:\n";
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "    - " << parser->getError(i)->desc() << "\n";
        }
        return false;
    }
    std::cout << "[+] ONNX graph parsed successfully.\n";

    auto builder_config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!builder_config) {
        std::cerr << "[!] Failed to create IBuilderConfig.\n";
        return false;
    }

    // Set memory pool workspace limit
    builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, config.workspace_size_bytes);

    // FP16 Precision Tactic Selection
    if (config.enable_fp16 && builder->platformHasFastFp16()) {
        std::cout << "[*] Enabling FP16 mixed precision mode...\n";
        builder_config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    // INT8 Precision Mode & Calibrator
    if (config.enable_int8 && builder->platformHasFastInt8()) {
        std::cout << "[*] Enabling INT8 quantization mode...\n";
        builder_config->setFlag(nvinfer1::BuilderFlag::kINT8);
        if (calibrator) {
            builder_config->setInt8Calibrator(calibrator);
            std::cout << "[+] Attached C++ IInt8Calibrator to builder config.\n";
        }
    }

    // Dynamic Batch / Resolution Profile Configuration
    auto profile = builder->createOptimizationProfile();
    if (profile) {
        nvinfer1::Dims min_dims{4, {config.min_batch, config.input_channels, config.input_height, config.input_width}};
        nvinfer1::Dims opt_dims{4, {config.opt_batch, config.input_channels, config.input_height, config.input_width}};
        nvinfer1::Dims max_dims{4, {config.max_batch, config.input_channels, config.input_height, config.input_width}};

        profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kMIN, min_dims);
        profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kOPT, opt_dims);
        profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kMAX, max_dims);

        builder_config->addOptimizationProfile(profile);
        std::cout << "[+] Added dynamic optimization profile for tensor: " << config.input_tensor_name
                  << " (Batch: min=" << config.min_batch << ", opt=" << config.opt_batch << ", max=" << config.max_batch << ")\n";
    }

    std::cout << "[*] Compiling and optimizing TensorRT Plan (timing CUDA kernel tactics)... This may take a few minutes.\n";
    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *builder_config));
    if (!plan) {
        std::cerr << "[!] Failed to build serialized network plan.\n";
        return false;
    }

    std::cout << "[+] Successfully compiled plan! Size: " << (plan->size() / (1024 * 1024)) << " MB\n";

    // Save serialized engine to disk
    std::ofstream out_file(config.engine_output_path, std::ios::binary);
    if (!out_file) {
        std::cerr << "[!] Cannot open output path to save engine: " << config.engine_output_path << "\n";
        return false;
    }
    out_file.write(reinterpret_cast<const char*>(plan->data()), plan->size());
    out_file.close();

    std::cout << "[+] Serialized engine plan saved to: " << config.engine_output_path << "\n";
    return true;
}

bool TensorRTEngine::load_engine(const std::string& engine_path) {
    std::cout << "[*] Loading serialized TensorRT engine from: " << engine_path << "\n";
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[!] Failed to open engine file: " << engine_path << "\n";
        return false;
    }

    size_t size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> engine_data(size);
    file.read(engine_data.data(), size);
    file.close();

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        std::cerr << "[!] Failed to create IRuntime.\n";
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) {
        std::cerr << "[!] Failed to deserialize CUDA engine.\n";
        return false;
    }

    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        std::cerr << "[!] Failed to create IExecutionContext.\n";
        return false;
    }

    inspect_tensors();
    std::cout << "[+] TensorRT Engine loaded and execution context created successfully!\n";
    return true;
}

void TensorRTEngine::inspect_tensors() {
    tensors_.clear();
    int nb_tensors = engine_->getNbIOTensors();

    std::cout << "[*] Inspecting Engine IO Tensors (" << nb_tensors << " total):\n";
    for (int i = 0; i < nb_tensors; ++i) {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::TensorIOMode io_mode = engine_->getTensorIOMode(name);
        nvinfer1::DataType dtype = engine_->getTensorDataType(name);
        nvinfer1::Dims dims = engine_->getTensorShape(name);

        TensorInfo info;
        info.name = name;
        info.is_input = (io_mode == nvinfer1::TensorIOMode::kINPUT);
        info.dtype = dtype;
        info.dims = dims;
        info.volume = calculate_volume(dims);
        info.size_bytes = info.volume * get_element_size(dtype);

        std::cout << "    [" << (info.is_input ? "INPUT " : "OUTPUT") << "] "
                  << name << " (Dims: ";
        for (int d = 0; d < dims.nbDims; ++d) {
            std::cout << dims.d[d] << (d < dims.nbDims - 1 ? "x" : "");
        }
        std::cout << ", Volume: " << info.volume << ", Size: " << info.size_bytes << " bytes)\n";

        tensors_.push_back(info);
    }
}

const TensorInfo* TensorRTEngine::get_tensor_info(const std::string& name) const {
    for (const auto& t : tensors_) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

bool TensorRTEngine::set_input_dimensions(const std::string& tensor_name, const nvinfer1::Dims& dims) {
    if (!context_) return false;
    return context_->setInputShape(tensor_name.c_str(), dims);
}

bool TensorRTEngine::set_tensor_address(const std::string& tensor_name, void* device_ptr) {
    if (!context_) return false;
    return context_->setTensorAddress(tensor_name.c_str(), device_ptr);
}

bool TensorRTEngine::enqueue_async(cudaStream_t stream) {
    if (!context_) return false;
    return context_->enqueueV3(stream);
}

} // namespace edge_ai::engine
