#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#include <queue>
#include <vector>

template <typename T> class framequeue {
private:
  std::queue<T> queue_;
  std::mutex mtx_;

public:
  // 1. Copy version: accepts an lvalue (const T&) -> duplicates every byte
  void push_copy(const T &item) {
    std::lock_guard<std::mutex> lock(mtx_);
    queue_.push(item);
  }

  // 2. Move version: accepts an rvalue (T&&) -> transfers the internal pointer
  // in O(1)
  void push_move(T &&item) {
    // Note: 'item' has a name here, so it is an lvalue inside this function.
    // We use std::move(item) again to pass it as an rvalue into queue_.
    std::lock_guard<std::mutex> lock(mtx_);
    queue_.push(std::move(item));
  }
};

int main() {

  std::string video_path = "data/12449638_3840_2160_120fps.mp4";
  if (!std::filesystem::exists(video_path)) {
    video_path = "cpp_basics/data/12449638_3840_2160_120fps.mp4";
  }

  cv::VideoCapture cap(video_path);
  if (!cap.isOpened()) {
    std::cerr << "failed to open video file: " << video_path << "\n";
    return -1;
  }

  cv::Mat frame;
  cap >> frame; // 3840 x 2160 x 3 bytes

  if (frame.empty()) {
    std::cerr << "failed to extract frame. \n";
    return -1;
  }

  // extract fps and dim dynamically
  double fps = cap.get(cv::CAP_PROP_FPS);
  size_t frame_bytes = frame.total() * frame.elemSize();

  std::cout << "resolution: " << frame.cols << "x" << frame.rows << "@" << fps
            << "FPS\n";
  std::cout << "Frame Size: " << frame_bytes / (1024.0 * 1024.0) << " MB\n";

  // 4. Wrap the raw frame bytes into your buffer
  std::vector<uint8_t> frame_buffer(frame.data, frame.data + frame_bytes);

  std::cout << "Buffer Size: " << frame_bytes / (1024.0 * 1024.0) << " MB\n";
  std::cout << "Original RAM Address: "
            << static_cast<const void *>(frame_buffer.data()) << "\n\n";

  framequeue<std::vector<uint8_t>> q;

  // --- TEST 1: PUSH BY COPY ---
  auto start_copy = std::chrono::high_resolution_clock::now();
  q.push_copy(frame_buffer); // Allocates new ~24 MB and copies all bytes
  auto end_copy = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double, std::milli> copy_time = end_copy - start_copy;
  std::cout << "[Copy] Time taken: " << copy_time.count() << " ms\n";
  std::cout << "[Copy] Source still owns data? "
            << (frame_buffer.empty() ? "No" : "Yes")
            << " (Address: " << static_cast<const void *>(frame_buffer.data())
            << ")\n\n";

  // --- TEST 2: PUSH BY MOVE ---
  auto start_move = std::chrono::high_resolution_clock::now();
  q.push_move(std::move(frame_buffer)); // Transfers only the 8-byte pointer!
  auto end_move = std::chrono::high_resolution_clock::now();

  std::chrono::duration<double, std::milli> move_time = end_move - start_move;
  std::cout << "[Move] Time taken: " << move_time.count() << " ms\n";
  std::cout << "[Move] Source still owns data? "
            << (frame_buffer.empty() ? "No (Moved!)" : "Yes")
            << " (Address: " << static_cast<const void *>(frame_buffer.data())
            << ")\n";
}