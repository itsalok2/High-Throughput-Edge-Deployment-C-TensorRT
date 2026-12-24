#include "common/error_handling.hpp"
#include "engine/trt_engine.hpp"
#include "engine/trt_int8_calibrator.hpp"
#include "pipeline/double_buffered_pipeline.hpp"
#include <NvInferPlugin.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <ios>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>
#include <cmath>
#include <cstdio>
#include <sys/wait.h>
#include <filesystem>

using namespace edge_ai;

void print_benchmark_report(const std::vector<float> &latencies_ms,
                            const std::string &title = "Latency Report") {
  if (latencies_ms.empty())
    return;

  std::vector<float> sorted = latencies_ms;
  std::sort(sorted.begin(), sorted.end());
  const size_t n = sorted.size();
  auto at_pct = [&](double p) -> float {
    size_t idx = std::min(n - 1, static_cast<size_t>(n * p));
    return sorted[idx];
  };

  double avg = std::accumulate(sorted.begin(), sorted.end(), 0.0) / static_cast<double>(n);
  double fps = (avg > 1e-6) ? (1000.0 / avg) : 0.0;

  std::cout << std::fixed << std::setprecision(2) << "\n--- " << title << " ("
            << n << " frames) ---\n"
            << "Avg: " << avg << " ms | p50: " << at_pct(0.50)
            << " ms | p90: " << at_pct(0.90) << " ms | p95: " << at_pct(0.95)
            << " ms | p99: " << at_pct(0.99) << " ms\n"
            << "Throughput: " << std::setprecision(1) << fps << " FPS\n";
}

// Safely single-quotes paths containing spaces or '&' for POSIX popen()
std::string shell_quote(const std::string &s) {
  std::string out = "'";
  for (char c : s) {
    if (c == '\'')
      out += "'\\''";
    else
      out += c;
  }
  out += "'";
  return out;
}

// Reads exact frame_bytes across OS pipe chunks.
// Returns true on full frame, false on clean EOF (got == 0) or truncated tail.
bool read_exact_bytes(FILE *fp, uint8_t *dst, size_t frame_bytes, size_t &actual_read) {
  actual_read = 0;
  while (actual_read < frame_bytes) {
    size_t n = std::fread(dst + actual_read, 1, frame_bytes - actual_read, fp);
    if (n == 0) {
      return false;
    }
    actual_read += n;
  }
  return true;
}

// Filters NaNs, clamps boxes to image bounds, and drops degenerate <1px boxes
std::vector<pipeline::Detection>
sanitize_detections(const std::vector<pipeline::Detection> &raw_dets, int max_w, int max_h) {
  std::vector<pipeline::Detection> clean;
  clean.reserve(raw_dets.size());
  const float fw = static_cast<float>(max_w);
  const float fh = static_cast<float>(max_h);

for (const auto &d : raw_dets) {
  if (!std::isfinite(d.x1) || !std::isfinite(d.y1) || !std::isfinite(d.x2) ||
      !std::isfinite(d.y2) || !std::isfinite(d.score) || d.class_id < 0 ) {
      continue;
    }
  
  pipeline::Detection c = d;
  c.x1 = std::clamp(c.x1, 0.0f, fw);
  c.y1 = std::clamp(c.y1, 0.0f, fh);
  c.x2 = std::clamp(c.x2, 0.0f, fw);
  c.y2 = std::clamp(c.y2, 0.0f, fh);
  if ((c.x2 - c.x1) >= 1.0f && (c.y2 - c.y1) >= 1.0f) {
    clean.push_back(c);
  }  
}
return clean;
}

void write_jsonl_record(std::ofstream &out, size_t frame_idx, float engine_ms,
                        const std::vector<pipeline::Detection> &dets) {
  out << std::fixed << std::setprecision(3) << "{\"frame\": " << frame_idx
      << ", \"latency_ms\": " << engine_ms << ", \"num_boxes\": " << dets.size()
      << ", \"boxes\": [";
  for (size_t i = 0; i < dets.size(); ++i) {
    const auto &d = dets[i];
    out << "{\"x1\": " << d.x1 << ", \"y1\": " << d.y1 << ", \"x2\": " << d.x2
        << ", \"y2\": " << d.y2 << ", \"score\": " << std::setprecision(4)
        << d.score << std::setprecision(3) << ", \"class_id\": " << d.class_id
        << "}" << (i + 1 < dets.size() ? ", " : "");
  }
  out << "]}\n";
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
  std::string video_path;
  std::string dump_jsonl_path = "artifacts/test_outputs/dets.jsonl";
  std::string decoder = "auto"; // "auto", "h264_cuvid", "hevc_cuvid", or "cpu"
  int max_frames = 0;
  int repeat_count = 1; // >1 = §5.2 dense-crowd NMS stress test on --image-bgr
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
    else if (arg == "--video" && i + 1 < argc) {
      mode = "video";
      video_path = argv[++i];
    } else if (arg == "--dump-jsonl" && i + 1 < argc)
      dump_jsonl_path = argv[++i];
    else if (arg == "--decoder" && i + 1 < argc)
      decoder = argv[++i];
    else if (arg == "--max-frames" && i + 1 < argc)
      max_frames = std::stoi(argv[++i]);
    else if (arg == "--repeat" && i + 1 < argc)
      repeat_count = std::stoi(argv[++i]);
  }

  if (raw_w <= 0 || raw_h <= 0) {
    std::cerr << "[!] Invalid frame dimensions: " << raw_w << "x" << raw_h << "\n";
    return 1;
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
      std::cerr << "[!] engine build failed.\n";
      return 1;
    }
#else
    if (!trt_engine->build_engine_from_onnx(config)) {
      std::cerr << "[!] engine build failed.\n";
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

    if (repeat_count > 1) {
      std::vector<uint8_t> saved_img(host_ptr, host_ptr + expected_bytes);
      for (int i = 0; i < 20; ++i) {
        std::memcpy(pipeline.get_next_input_host_ptr(),saved_img.data(),expected_bytes);
        pipeline.submit_frame_async();
        pipeline.collect_results();
      }
      pipeline.flush_last();

      std::vector<float> stress_lat;
      stress_lat.reserve(static_cast<size_t>(repeat_count));
      for (int i = 0; i < repeat_count; ++i) {
        auto s0 = std::chrono::steady_clock::now();
        std::memcpy(pipeline.get_next_input_host_ptr(), saved_img.data(),expected_bytes);
        pipeline.submit_frame_async();
        auto d = pipeline.collect_results();
        (void)d;
        auto s1 = std::chrono::steady_clock::now();
        stress_lat.push_back(std::chrono::duration<float,std::milli>(s1 - s0).count());
      }
      pipeline.flush_last();
      print_benchmark_report(stress_lat, "Real-Image Active-NMS Stress Benchmark");
    }
    return 0;
  }

  if (mode == "video") {
    if (video_path.empty() || !std::filesystem::exists(video_path)) {
      std::cerr << "[!] Video file not found: " << video_path << "\n";
      return 1;
    }

    if (auto parent = std::filesystem::path(dump_jsonl_path).parent_path(); !parent.empty()) {
      std::filesystem::create_directories(parent);
    }

    std::ofstream jsonl_out(dump_jsonl_path);
    if (!jsonl_out.is_open()) {
      std::cerr << "[!] Cannot open JSONL output: " << dump_jsonl_path << "\n";
      return 1;
    }

    const size_t frame_bytes = static_cast<size_t>(raw_w) * static_cast<size_t>(raw_h) * 3;

    // 1. Warmup GPU clocks & caches BEFORE starting Timer B or opening ffmpeg
    for (int i = 0; i < 20; ++i) {
      uint8_t *ptr = pipeline.get_next_input_host_ptr();
      std::memset(ptr, 114, frame_bytes);
      pipeline.submit_frame_async();
      pipeline.collect_results();
    }
    pipeline.flush_last();

    // 2 build safe ffmpeg nvdec raw-video command 
    std::string hw_args;
    if (decoder == "cpu") {
      hw_args = "";
    } else if (decoder == "auto") {
      hw_args = "-hwaccel cuda ";
    } else {
      hw_args = "-hwaccel cuda -c:v " + shell_quote(decoder) + " ";
    }

    std::string cmd = "ffmpeg -nostdin -loglevel error " + hw_args + "-i " +
                      shell_quote(video_path) + " -s " + std::to_string(raw_w) +
                      "x" + std::to_string(raw_h) + " -f rawvideo -pix_fmt bgr24 -";

    std::cout << "[*] Streaming video via: " << cmd << "\n";
    FILE *pipe = popen(cmd.c_str(),"r");
    if (!pipe) {
      std::cerr << "[!] popen() failed to launch ffmpeg.\n";
      return 1;
    }

    std::vector<float> timer_a_engine_ms;
    std::vector<float> timer_b_wall_ms;
    size_t frame_read = 0;
    size_t total_detections = 0;
    size_t frame_emitted = 0;
    bool stopped_at_limit = false;

    const auto wall_total_t0 = std::chrono::steady_clock::now();

    while (true) {
      if (max_frames > 0 && frame_read >= static_cast<size_t>(max_frames)) {
        stopped_at_limit = true;
        break;
      }
      
      const auto tb0 = std::chrono::steady_clock::now();

      // Acquire idle ping-pong host buffer WHILE previous frame runs on GPU
      uint8_t *host_ptr = pipeline.get_next_input_host_ptr();
      size_t got = 0;
      if (!read_exact_bytes(pipe, host_ptr, frame_bytes, got)) {
        if (got > 0) {
        std::cerr << "[!] Warning: dropping truncated trailing frame (" << got
                    << " / " << frame_bytes << " bytes).\n";
      }
      break;
    }

    //timer A: pure cpp engine (h2d + cuda preprocess + trt + active nms + d2h)
    const auto ta0 = std::chrono::steady_clock::now();
    pipeline.submit_frame_async();
    auto prev_raw_dets = pipeline.collect_results();
    const auto ta1 = std::chrono::steady_clock::now();

    // On frame 0, prev_raw_dets is empty because frame 0 is still in flight.
    // For frames_read >= 1, prev_raw_dets belongs to (frames_read - 1).
    if (frame_read > 0) {
      float eng_ms = std::chrono::duration<float, std::milli>(ta1 - ta0).count();
      float wall_ms = std::chrono::duration<float, std::milli>(ta1 - tb0).count();

      timer_a_engine_ms.push_back(eng_ms);
      timer_b_wall_ms.push_back(wall_ms);

      auto clean = sanitize_detections(prev_raw_dets, raw_w, raw_h);
      total_detections += clean.size();
      write_jsonl_record(jsonl_out,frame_read - 1, eng_ms, clean);
      ++frame_emitted;
    }
    ++frame_read;
  }

  //drain the final in-flight frame (belongs to frame_read -1)
  if (frame_read > 0) {
    const auto ta0 = std::chrono::steady_clock::now();
    auto last_raw_dets = pipeline.flush_last();
    const auto ta1 = std::chrono::steady_clock::now();

    float eng_ms = std::chrono::duration<float, std::milli>(ta1 - ta0).count();
    timer_a_engine_ms.push_back(eng_ms);
    timer_b_wall_ms.push_back(eng_ms);

    auto clean = sanitize_detections(last_raw_dets, raw_w, raw_h);
    total_detections += clean.size();
    write_jsonl_record(jsonl_out, frame_read - 1, eng_ms, clean);
    ++frame_emitted;
  }

  const auto wall_total_t1 = std::chrono::steady_clock::now();
  int rc = pclose(pipe);
  int exit_code = WIFEXITED(rc) ? WEXITSTATUS(rc) : rc;

  if (frame_read == 0) {
    std::cerr << "[!] 0 frames decoded from " << video_path
                << " (ffmpeg exit=" << exit_code << ").\n";
      return 1;
  }
  if(exit_code != 0 && !stopped_at_limit) {
    std::cerr << "[!] Warning: ffmpeg exited with code " << exit_code << "\n";
  }

  double total_sec = std::chrono::duration<double>(wall_total_t1 - wall_total_t0).count();
  double e2e_fps = (total_sec > 1e-6) ? (static_cast<double>(frame_emitted) / total_sec) : 0.0;

  print_benchmark_report(timer_a_engine_ms,"Timer A: Core C++ Engine + Active NMS");
  print_benchmark_report(timer_b_wall_ms,  "Timer B: Per-Frame Pipe Read + Engine");

  std::cout << std::fixed << std::setprecision(2)
              << "\n[+] Video Summary: " << frame_emitted << "/" << frame_read
              << " frames emitted | " << total_detections << " total boxes ("
              << (static_cast<double>(total_detections) / frame_emitted)
              << " avg boxes/frame)\n"
              << "[+] Total Wall Time: " << total_sec
              << " s -> True End-to-End Pipe FPS: " << std::setprecision(1)
              << e2e_fps << " FPS\n"
              << "[+] Saved JSONL detections to: " << dump_jsonl_path << "\n";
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