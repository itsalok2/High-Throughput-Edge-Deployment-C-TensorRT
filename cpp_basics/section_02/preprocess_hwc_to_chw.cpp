#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>

int main() {
  const std::string video_path = "data/12269404_2320_1080_30fps.mp4";
  cv::VideoCapture cap(video_path);

  if (!cap.isOpened()) {
    std::cerr << "error cant open video:" << video_path << "\n";
    return -1;
  }

  cv::Mat frame;
  cap >> frame;
  if (frame.empty()) {
    std::cerr << "error blank frame";
    return -1;
  }

  const int W = frame.cols;                             // 2320
  const int H = frame.rows;                             // 1080
  const size_t plane_size = static_cast<size_t>(W) * H; // 2,505,600 floats
  const size_t total_floats = 3 * plane_size; // 7,516,800 floats (~28.67 MB)

  // RAII Allocation: Heap memory is bound to the stack lifecycle of chw_tensor
  std::unique_ptr<float[]> chw_tensor = std::make_unique<float[]>(total_floats);

  const uint8_t *read_ptr = frame.data;
  auto start = std::chrono::high_resolution_clock::now();

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      size_t read_index = (static_cast<size_t>(y) * W + x) * 3;
      uint8_t b = read_ptr[read_index + 0];
      uint8_t g = read_ptr[read_index + 1];
      uint8_t r = read_ptr[read_index + 2];

      size_t pixel_offset = static_cast<size_t>(y) * W + x;
      chw_tensor[0 * plane_size + pixel_offset] = r / 255.0f; // Red plane
      chw_tensor[1 * plane_size + pixel_offset] = g / 255.0f; // Green plane
      chw_tensor[2 * plane_size + pixel_offset] = b / 255.0f; // Blue plane
    }
  }

  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> duration = end - start;

  std::cout << "Dimensions: " << W << "x" << H << "\n";
  std::cout << "Heap Allocated (RAII): "
            << (total_floats * sizeof(float)) / (1024.0 * 1024.0) << " MB\n";
  std::cout << "Preprocessing Time: " << duration.count() << " ms\n";
  std::cout << "Verification Pixel(0,0) -> R: " << chw_tensor[0]
            << ", G: " << chw_tensor[plane_size]
            << ", B: " << chw_tensor[2 * plane_size] << "\n";

  // No delete[] required: memory automatically frees when returning from main()
  return 0;
}