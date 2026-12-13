#include "engine/trt_engine.hpp"
#include <cstddef>
#include <fstream> 
#include <iostream> 
#include <memory>

namespace edge_ai::engine {

static size_t get_element_size(nvinfer1::DataType dtype) {
    switch (dtype) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF:  return 2;
        case nvinfer1::DataType::kINT8:  return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kBOOL:  return 1;
        default: return 4;
    }
}

static size_t calculate_volume(const nvinfer1::Dims& dims) {
    size_t vol = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] > 0) vol *= dims.d[i];
    }
    return vol;
}

TensorRTEngine::TensorRTEngine(nvinfer1::ILogger::Severity min_log_severity)
    : logger_(min_log_severity) {}

TensorRTEngine::~TensorRTEngine() = default;

// Note: If your ONNX model was already trained with quantization baked in—called "\n"
//              QAT—TensorRT doesn't need sample images to measure anything, so calibrator isn't needed.
#if NV_TENSORRT_MAJOR < 11
bool TensorRTEngine::build_engine_from_onnx(
    const EngineBuildConfig& config, nvinfer1::IInt8Calibrator* calibrator
) {
#else
bool TensorRTEngine::build_engine_from_onnx(
    const EngineBuildConfig& config
) {
#endif
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger_));
#if NV_TENSORRT_MAJOR < 11
    const auto network_flags = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#else
    const uint32_t network_flags = 0U; // TRT 11+ is always explicit-batch & strongly typed
#endif
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(network_flags));
    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network,logger_));

    if (!parser->parseFromFile(config.onnx_path.c_str(), static_cast<int>
(nvinfer1::ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i)
        std::cerr << "parser error:" << parser->getError(i)-> desc() << "\n";
    return false;
        }
    
    auto builder_config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, config.workspace_size_bytes);

#if NV_TENSORRT_MAJOR < 11
    if (config.enable_fp16 && builder->platformHasFastFp16())
        builder_config->setFlag(nvinfer1::BuilderFlag::kFP16);
    if (config.enable_int8 && builder->platformHasFastInt8()) {
        builder_config->setFlag(nvinfer1::BuilderFlag::kINT8);
        if (calibrator) builder_config->setInt8Calibrator(calibrator);
    }
#else
    if (config.enable_int8) {
        std::cout << "[*] TensorRT 11+ uses strongly-typed ONNX (Q/DQ nodes) instead of legacy INT8 calibrator.\n";
    }
#endif

    // min_d (kMIN): The smallest input shape you'll ever send (e.g., [1, 3, 640, 640] = 1 image at a time).
    // opt_d (kOPT): The most common shape you'll run (e.g., [1, 3, 640, 640]). TensorRT benchmarks and picks its fastest CUDA kernels specifically for this size.
    // max_d (kMAX): The largest input shape you'll ever send (e.g., [4, 3, 640, 640] = 4 images at once). TensorRT uses this to allocate enough GPU memory.
    auto profile = builder->createOptimizationProfile();
    nvinfer1::Dims min_d{4, {config.min_batch, config.input_channels, config.input_height,config.input_width}};
    nvinfer1::Dims opt_d{4, {config.opt_batch, config.input_channels, config.input_height,config.input_width}};
    nvinfer1::Dims max_d{4, {config.max_batch, config.input_channels, config.input_height,config.input_width}};

    profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kMIN,min_d);
    profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kOPT,opt_d);
    profile->setDimensions(config.input_tensor_name.c_str(), nvinfer1::OptProfileSelector::kMAX,max_d);

    builder_config->addOptimizationProfile(profile);
    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network,*builder_config));

    if(!plan) return false;

    std::ofstream out(config.engine_output_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(plan->data()),plan->size());
    return true;
}

bool TensorRTEngine::load_engine(const std::string& engine_path){
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false; 
    size_t size = file.tellg();
    file.seekg(0,std::ios::beg);
    std::vector<char> data(size);
    file.read(data.data(), size);

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    engine_.reset(runtime_->deserializeCudaEngine(data.data(), size));
    context_.reset(engine_->createExecutionContext());
    if(!runtime_ || !engine_ || !context_) return false;

    inspect_tensors();
    return true;
}

void TensorRTEngine::inspect_tensors() {
    tensors_.clear();

    for (int i = 0; i < engine_->getNbIOTensors(); i++) {
        const char* name = engine_->getIOTensorName(i);
        TensorInfo info;
        info.name = name; 
        info.is_input = (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);
        info.dtype = engine_-> getTensorDataType(name);
        info.dims = engine_->getTensorShape(name);
        info.volume = calculate_volume(info.dims);
        info.size_bytes = info.volume * get_element_size(info.dtype);
        tensors_.push_back(info);
    }
}

const TensorInfo* TensorRTEngine::get_tensor_info(const std::string& name) const {
    for (const auto& t : tensors_) if (t.name == name) return &t;
    return nullptr;
}

bool TensorRTEngine::set_input_dimensions(const std::string& name, const nvinfer1::Dims& dims) {
    return context_ && context_->setInputShape(name.c_str(), dims);
}

bool TensorRTEngine::set_tensor_address(const std::string& name, void* device_ptr) {
    return context_ && context_->setTensorAddress(name.c_str(), device_ptr);
}

bool TensorRTEngine::enqueue_async(cudaStream_t stream) {
    return context_ && context_->enqueueV3(stream);
}

}