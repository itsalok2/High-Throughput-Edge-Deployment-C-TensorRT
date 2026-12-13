#include "common/error_handling.hpp"
#include "engine/trt_engine.hpp"
#include "engine/trt_int8_calibrator.hpp"
#include "pipeline/double_buffered_pipeline.hpp"
#include <NvInferPlugin.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace edge_ai;

void print_benchmark_report(const std::vector<float> &latencies_ms) {
  if (latencies_ms.empty())
    return;

  std::vector<float> sorted = latencies_ms;
  std::sort(sorted.begin(), sorted.end());

  double avg =
      std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
  float p50 = sorted[static_cast<size_t>(sorted.size() * 0.50)];
  float p90 = sorted[static_cast<size_t>(sorted.size() * 0.90)];
  float p95 = sorted[static_cast<size_t>(sorted.size() * 0.95)];
  float p99 = sorted[static_cast<size_t>(sorted.size() * 0.99)];

  std::cout << std::fixed << std::setprecision(2) << "\n--- Latency Report ("
            << sorted.size() << " frames) ---\n"
            << "Avg: " << avg << " ms | p50: " << p50 << " ms | p90: " << p90
            << " ms | p95: " << p95 << " ms | p99: " << p99 << " ms\n"
            << "Throughput: " << std::setprecision(1) << (1000.0 / avg)
            << " FPS\n";
}

int main(int argc, char **argv) {
  initLibNvInferPlugins(nullptr, "");
  std::string mode = "benchmark";
  std::string onnx_path = "artifacts/onnx_files/yolov8n_efficient_nms.onnx";
  std::string engine_path = "artifacts/yolov8n_efficient_nms.engine";
  bool enable_int8 = false; 

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--build") mode = "build";
    else if (arg == "--int8") enable_int8 = true;
    else if (arg == "--onnx" && i + 1 < argc) onnx_path = argv[++i];
    else if (arg == "--engine" && i + 1 < argc) engine_path = argv[++i];
  }

  auto trt_engine = std::make_shared<engine::TensorRTEngine>();

  if (mode == "build") {
    engine::EngineBuildConfig config;
    config.onnx_path = onnx_path;
    config.engine_output_path = engine_path;
    config.enable_fp16 = true;
    config.enable_int8 = enable_int8;

#if NV_TENSORRT_MAJOR < 11
    std::unique_ptr<engine::Int8EntropyCalibrator2> calibrator;
    if (enable_int8) {
      std::vector<std::string> dummy_imgs(100, "sample.jpg");
      calibrator = std::make_unique<engine::Int8EntropyCalibrator2>(
        1,640,640,3, dummy_imgs, "artifacts/calibration.cache"
      );
    }

    if (!trt_engine->build_engine_from_onnx(config, calibrator.get())) {
      std::cerr << "[!] engine build faild.\n";
      return 1;
    }
#else
    if (!trt_engine->build_engine_from_onnx(config)) {
      std::cerr << "[!] engine build faild.\n";
      return 1;
    }
#endif

    std::cout << "[+] Engine saved to: " << engine_path << "\n";
    return 0;
  }

  constexpr int RAW_W = 1920, RAW_H = 1080, MODEL_W = 640, MODEL_H = 640;

  if (!trt_engine->load_engine(engine_path)) {
    std::cerr << "[!] Failed to load engine: " << engine_path << "\n";  
    return 1;
  }
  trt_engine->set_input_dimensions("images", nvinfer1::Dims{4,{1,3,MODEL_H, MODEL_W}});

  pipeline::DoubleBufferedPipeline pipeline(trt_engine, RAW_W, RAW_H, MODEL_W, MODEL_H);

  // Warmup (stabilizes GPU clocks & CUDA caches)
  for (int i = 0; i < 20; ++i) {
    uint8_t* ptr = pipeline.get_next_input_host_ptr();
    std::memset(ptr,114, RAW_W * RAW_H * 3);
    pipeline.submit_frame_async();
    pipeline.collect_results();
  }
  
  pipeline.flush_last();

  // Timed benchmark loop
    constexpr int NUM_FRAMES = 200;
    std::vector<float> latencies;
    latencies.reserve(NUM_FRAMES);

    for (int i = 0; i < NUM_FRAMES; ++i) {
        auto t0 = std::chrono::steady_clock::now();

        uint8_t* ptr = pipeline.get_next_input_host_ptr();
        std::memset(ptr, 120 + (i % 20), RAW_W * RAW_H * 3);
        pipeline.submit_frame_async();
        auto dets = pipeline.collect_results();

        auto t1 = std::chrono::steady_clock::now();
        latencies.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
    }
    pipeline.flush_last();

    print_benchmark_report(latencies);
    return 0;
}