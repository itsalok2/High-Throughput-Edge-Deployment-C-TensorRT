#include "common/error_handling.hpp"
#include "engine/trt_engine.hpp"
#include "engine/trt_int8_calibrator.hpp"
#include "pipeline/double_buffered_pipeline.hpp"
#include <NvInferPlugin.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include <filesystem>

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
  std::string image_bgr_path;
  std::string dump_json_path = "artifacts/test_outputs/trt_detections.json";
  std::string calib_dir = "data/test_suite/calib_bgr";
  std::string calib_cache = "artifacts/calibration.cache";
  int raw_h = 1080;
  int raw_w = 1920;
  bool enable_int8 = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--build")
      mode = "build";
    else if (arg == "--int8")
      enable_int8 = true;
    else if (arg == "--onnx" && i + 1 < argc)
      onnx_path = argv[++i];
    else if (arg == "--engine" && i + 1 < argc)
      engine_path = argv[++i];
    else if (arg == "--image-bgr" && i + 1 < argc) {
      mode = "image";
      image_bgr_path = argv[++i];
    } else if (arg == "--width" && i + 1 < argc)
      raw_w = std::stoi(argv[++i]);
    else if (arg == "--height" && i + 1 < argc)
      raw_h = std::stoi(argv[++i]);
    else if (arg == "--dump-json" && i + 1 < argc)
      dump_json_path = argv[++i];
    else if (arg == "--calib-dir" && i + 1 < argc)
      calib_dir = argv[++i];
    else if (arg == "--calib-cache" && i + 1 < argc)
      calib_cache = argv[++i];
  }

  auto trt_engine = std::make_shared<engine::TensorRTEngine>();

  if (mode == "build") {
    engine::EngineBuildConfig config;
    config.onnx_path = onnx_path;
    config.engine_output_path = engine_path;
    config.enable_fp16 = true;
    config.enable_int8 = enable_int8;

#if NV_TENSORRT_MAJOR < 11
    std::unique_ptr<engine::Int8MinMaxCalibrator> calibrator;
    if (enable_int8) {
      std::vector<std::string> calib_imgs;
      if (std::filesystem::exists(calib_dir)) {
        for (const auto &entry : std::filesystem::directory_iterator(calib_dir)) {
          if (entry.is_regular_file() && entry.path().extension() == ".cbgr") {
            calib_imgs.push_back(entry.path().string());
          }
        }
      }
      std::sort(calib_imgs.begin(), calib_imgs.end());

      if (calib_imgs.empty()) {
        std::cerr << "[!] No .cbgr calibration files found in: " << calib_dir
                  << "\n    Run: python3 scripts/prepare_calib_set.py\n";
        return 1;
      }

      std::cout << "[*] Found " << calib_imgs.size()
                << " calibration frames in " << calib_dir << "\n";
      calibrator = std::make_unique<engine::Int8MinMaxCalibrator>(
          1, 640, 640, 3, calib_imgs, calib_cache);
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

  constexpr int MODEL_W = 640, MODEL_H = 640;

  if (!trt_engine->load_engine(engine_path)) {
    std::cerr << "[!] Failed to load engine: " << engine_path << "\n";
    return 1;
  }
  trt_engine->set_input_dimensions("images",
                                   nvinfer1::Dims{4, {1, 3, MODEL_H, MODEL_W}});

  pipeline::DoubleBufferedPipeline pipeline(trt_engine, raw_w, raw_h, MODEL_W,
                                            MODEL_H);

  if (mode == "image") {
    const size_t expected_bytes =
        static_cast<size_t>(raw_w) * static_cast<size_t>(raw_h) * 3;

    std::ifstream in(image_bgr_path, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
      std::cerr << "[!] Failed to open raw BGR file: " << image_bgr_path
                << "\n";
      return 1;
    }

    const auto file_size = static_cast<size_t>(in.tellg());
    if (file_size != expected_bytes) {
      std::cerr << "[!] Size mismatch: got " << file_size << " bytes, expected "
                << expected_bytes << " (" << raw_w << "x" << raw_h << "x3).\n";
      return 1;
    }

    in.seekg(0, std::ios::beg);

    // 1 warmup pass so single-image latency isn't skewed by lazy CUDA init
    uint8_t *warmup_ptr = pipeline.get_next_input_host_ptr();
    std::memset(warmup_ptr, 114, expected_bytes);
    pipeline.submit_frame_async();
    pipeline.flush_last();

    // Load real BGR pixels directly into pinned host buffer
    uint8_t *host_ptr = pipeline.get_next_input_host_ptr();
    in.read(reinterpret_cast<char *>(host_ptr),
            static_cast<std::streamsize>(expected_bytes));

    auto t0 = std::chrono::steady_clock::now();
    pipeline.submit_frame_async();
    // Single frame: submit_frame_async() flipped active_slot_idx_, so
    // flush_last() collects the slot we just submitted.
    auto dets = pipeline.flush_last();
    auto t1 = std::chrono::steady_clock::now();
    float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    std::cout << std::fixed << std::setprecision(2)
              << "[+] C++ TRT detections: " << dets.size() << " boxes in " << ms
              << " ms (" << raw_w << "x" << raw_h << " -> 640x640)\n";

    std::ofstream out(dump_json_path);
    if (!out.is_open()) {
      std::cerr << "failed to open output json: " << dump_json_path << "\n";
      return 1;
    }

    out << std::fixed << std::setprecision(4) << "[\n";
    for (size_t i = 0; i < dets.size(); ++i) {
      const auto &d = dets[i];
      out << "  {\"x1\": " << d.x1 << ", \"y1\": " << d.y1
          << ", \"x2\": " << d.x2 << ", \"y2\": " << d.y2
          << ", \"score\": " << d.score << ", \"class_id\": " << d.class_id
          << "}" << (i + 1 < dets.size() ? "," : "") << "\n";
    }
    out << "]\n";
    return 0;
  }

  // --- Default Mode: 200-Frame Synthetic Throughput Benchmark ---
  const size_t raw_bytes =
      static_cast<size_t>(raw_w) * static_cast<size_t>(raw_h) * 3;
  for (int i = 0; i < 20; ++i) {
    uint8_t *ptr = pipeline.get_next_input_host_ptr();
    std::memset(ptr, 114, raw_bytes);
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

    uint8_t *ptr = pipeline.get_next_input_host_ptr();
    std::memset(ptr, 120 + (i % 20), raw_bytes);
    pipeline.submit_frame_async();
    auto dets = pipeline.collect_results();

    auto t1 = std::chrono::steady_clock::now();
    latencies.push_back(
        std::chrono::duration<float, std::milli>(t1 - t0).count());
  }
  pipeline.flush_last();

  print_benchmark_report(latencies);
  return 0;
}