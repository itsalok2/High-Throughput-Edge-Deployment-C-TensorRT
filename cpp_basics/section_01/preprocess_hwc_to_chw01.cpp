#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <vector>

int main() {
  const std::string video_path = "cpp_basics/data/12269404_2320_1080_30fps.mp4";
  cv::VideoCapture cap(video_path);

  if (!cap.isOpened()) {
    std::cerr << "error can't open video:" << video_path << '\n';
    return -1;
  }

  cv::Mat frame;
  cap >> frame; // Loads 1st frame: 2320x1080, uint8 BGR (HWC)
  if (frame.empty()) {
    std::cerr << "error blank frame retrieved.\n";
    return -1;
  }

  const int W = frame.cols;
  const int H = frame.rows;
  // static_cast<TARGET_TYPE>(variable)
  const size_t plane_size = static_cast<size_t>(W) * H; // 2,505,600 floats
  const size_t total_floats =
      3 * plane_size; // 7,516,800 floats (30,067,200 bytes)

  // 1. Allocate ~30MB float buffer dynamically on the Heap
  float *chw_tensor = new float[total_floats];

  const int TOTAL_BENCHMARK_FRAMES = 500;
  std::vector<double> latencies_ms;
  latencies_ms.reserve(TOTAL_BENCHMARK_FRAMES);

  std::cout << "Benchmarking " << TOTAL_BENCHMARK_FRAMES
            << " frames (original single-thread)...\n";

  for (int i = 0; i < TOTAL_BENCHMARK_FRAMES; ++i) {
    if (!cap.read(frame)) {
      cap.set(cv::CAP_PROP_POS_FRAMES, 0);
      cap.read(frame);
    }

    const uint8_t *read_ptr = frame.data;
    auto start = std::chrono::high_resolution_clock::now();

    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        // Read index in HWC (Interleaved BGR)
        size_t read_index = (static_cast<size_t>(y) * W + x) * 3;
        uint8_t b = read_ptr[read_index + 0];
        uint8_t g = read_ptr[read_index + 1];
        uint8_t r = read_ptr[read_index + 2];

        // Destination index in planar RGB (CHW)
        size_t pixel_offset = static_cast<size_t>(y) * W + x;
        chw_tensor[0 * plane_size + pixel_offset] = r / 255.0f; // red plane
        chw_tensor[1 * plane_size + pixel_offset] = g / 255.0f; // green plane
        chw_tensor[2 * plane_size + pixel_offset] = b / 255.0f; // blue plane
      }
    }

    auto end = std::chrono::high_resolution_clock::now();
    latencies_ms.push_back(
        std::chrono::duration<double, std::milli>(end - start).count());
  }

  double total_ms =
      std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0);
  double avg_ms = total_ms / TOTAL_BENCHMARK_FRAMES;

  double min_ms = latencies_ms[0];
  double max_ms = latencies_ms[0];
  for (double t : latencies_ms) {
    if (t < min_ms)
      min_ms = t;
    if (t > max_ms)
      max_ms = t;
  }

  std::cout << "\n================ BENCHMARK REPORT ================\n";
  std::cout << "Frames Benchmarked: " << TOTAL_BENCHMARK_FRAMES << '\n';
  std::cout << "dimension:          " << W << "x" << H << '\n';
  std::cout << "Heap Allocated:     "
            << (total_floats * sizeof(float)) / (1024.0 * 1024.0) << " MB\n";
  std::cout << "Average Time:       " << avg_ms << " ms\n";
  std::cout << "Min Time:           " << min_ms << " ms\n";
  std::cout << "Max Time:           " << max_ms << " ms\n";
  std::cout << "Throughput:         " << (1000.0 / avg_ms) << " FPS\n";
  std::cout << "Verification Pixel(0,0) -> R: " << chw_tensor[0]
            << ", G: " << chw_tensor[plane_size]
            << ", B: " << chw_tensor[2 * plane_size] << "\n";
  std::cout << "==================================================\n";

  delete[] chw_tensor;
  chw_tensor = nullptr;
  return 0;
}
