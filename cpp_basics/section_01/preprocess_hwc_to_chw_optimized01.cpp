#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <vector>

int main() {
  const std::string video_path = "data/12269404_2320_1080_30fps.mp4";
  cv::VideoCapture cap(video_path);

  if (!cap.isOpened()) {
    std::cerr << "Error: Cannot open video: " << video_path << '\n';
    return -1;
  }

  cv::Mat frame;
  cap >> frame; // 2320x1080, uint8 BGR (HWC)
  if (frame.empty()) {
    std::cerr << "Error: Blank frame retrieved.\n";
    return -1;
  }

  const int W = frame.cols; // 2320
  const int H = frame.rows; // 1080
  const size_t plane_size =
      static_cast<size_t>(W) * H; // 2,505,600 floats per plane
  const size_t total_floats =
      3 * plane_size; // 7,516,800 floats (30,067,200 bytes)

  float *chw_tensor = new float[total_floats];
  const float norm_factor = 1.0f / 255.0f;

  // Use 4 threads (empirically the highest throughput without memory bus
  // congestion)
  const int benchmark_threads = 4;

  // =========================================================================
  // STEP 1: WARM-UP PHASE (10 iterations)
  // Avoids measuring CPU frequency ramp-up latency and OS initial page faults.
  // =========================================================================
  std::cout << "Warming up CPU and memory pages...\n";
  for (int w = 0; w < 10; ++w) {
#pragma omp parallel for num_threads(benchmark_threads) schedule(static)
    for (int y = 0; y < H; ++y) {
      const uint8_t *row_src = frame.data + static_cast<size_t>(y) * W * 3;
      size_t row_dst_offset = static_cast<size_t>(y) * W;

      float *r_dst = chw_tensor + 0 * plane_size + row_dst_offset;
      float *g_dst = chw_tensor + 1 * plane_size + row_dst_offset;
      float *b_dst = chw_tensor + 2 * plane_size + row_dst_offset;

      for (int x = 0; x < W; ++x) {
        size_t x3 = static_cast<size_t>(x) * 3;
        b_dst[x] = row_src[x3 + 0] * norm_factor;
        g_dst[x] = row_src[x3 + 1] * norm_factor;
        r_dst[x] = row_src[x3 + 2] * norm_factor;
      }
    }
  }

  // =========================================================================
  // STEP 2: BENCHMARK 500 FRAMES
  // Measures the preprocessing loop time independently of video file read time.
  // =========================================================================
  const int TOTAL_BENCHMARK_FRAMES = 500;
  std::vector<double> frame_times_ms;
  frame_times_ms.reserve(TOTAL_BENCHMARK_FRAMES);

  std::cout << "Benchmarking " << TOTAL_BENCHMARK_FRAMES << " frames across "
            << benchmark_threads << " threads...\n";

  for (int i = 0; i < TOTAL_BENCHMARK_FRAMES; ++i) {
    if (!cap.read(frame)) {
      // Loop video back to beginning when reaching end of file
      cap.set(cv::CAP_PROP_POS_FRAMES, 0);
      cap.read(frame);
    }

    const uint8_t *read_ptr = frame.data;

    auto start = std::chrono::high_resolution_clock::now();

#pragma omp parallel for num_threads(benchmark_threads) schedule(static)
    for (int y = 0; y < H; ++y) {
      const uint8_t *row_src = read_ptr + static_cast<size_t>(y) * W * 3;
      size_t row_dst_offset = static_cast<size_t>(y) * W;

      float *r_dst = chw_tensor + 0 * plane_size + row_dst_offset;
      float *g_dst = chw_tensor + 1 * plane_size + row_dst_offset;
      float *b_dst = chw_tensor + 2 * plane_size + row_dst_offset;

      for (int x = 0; x < W; ++x) {
        size_t x3 = static_cast<size_t>(x) * 3;
        b_dst[x] = row_src[x3 + 0] * norm_factor;
        g_dst[x] = row_src[x3 + 1] * norm_factor;
        r_dst[x] = row_src[x3 + 2] * norm_factor;
      }
    }

    auto end = std::chrono::high_resolution_clock::now();
    frame_times_ms.push_back(
        std::chrono::duration<double, std::milli>(end - start).count());
  }

  // =========================================================================
  // STEP 3: STATISTICAL REPORT
  // =========================================================================
  double total_ms =
      std::accumulate(frame_times_ms.begin(), frame_times_ms.end(), 0.0);
  double avg_ms = total_ms / TOTAL_BENCHMARK_FRAMES;

  double min_ms = frame_times_ms[0];
  double max_ms = frame_times_ms[0];
  for (double t : frame_times_ms) {
    if (t < min_ms)
      min_ms = t;
    if (t > max_ms)
      max_ms = t;
  }

  std::cout << "\n================ BENCHMARK REPORT ================\n";
  std::cout << "Frames Benchmarked: " << TOTAL_BENCHMARK_FRAMES << '\n';
  std::cout << "Threads Used:       " << benchmark_threads << '\n';
  std::cout << "Average Time:       " << avg_ms << " ms\n";
  std::cout << "Min Time:           " << min_ms << " ms\n";
  std::cout << "Max Time:           " << max_ms << " ms\n";
  std::cout << "Throughput:         " << (1000.0 / avg_ms) << " FPS\n";
  std::cout << "Verification Pixel: R: " << chw_tensor[0]
            << ", G: " << chw_tensor[plane_size]
            << ", B: " << chw_tensor[2 * plane_size] << "\n";
  std::cout << "==================================================\n";

  delete[] chw_tensor;
  chw_tensor = nullptr;

  return 0;
}
