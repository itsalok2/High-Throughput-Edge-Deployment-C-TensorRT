#pragma once

#include <vector>
#include <memory>
#include <chrono>
#include <cuda_runtime.h>
#include "common/error_handling.hpp"
#include "memory/cuda_pinned_allocator.hpp"
#include "preprocess/cuda_preprocess.cuh"
#include "engine/trt_engine.hpp"

namespace edge_ai::pipeline {

/**
 * @brief Represents a detection result returned by EfficientNMS_TRT.
 */
struct Detection {
    float x1, y1, x2, y2;
    float score;
    int class_id;
};

/**
 * @brief Independent stream execution slot holding all GPU and pinned host buffers
 *        for one stage of the ping-pong double buffer.
 */
struct PipelineSlot {
    int slot_id{0};
    cudaStream_t stream{nullptr};
    cudaEvent_t completion_event{nullptr};

    // Raw input image buffer (pinned host memory for rapid DMA copy)
    memory::HostPinnedBuffer<uint8_t> h_raw_frame;
    memory::DeviceBuffer<uint8_t> d_raw_frame;

    // Preprocessed network input buffer (device memory, CHW float32)
    memory::DeviceBuffer<float> d_input_tensor;

    // EfficientNMS_TRT output device buffers
    memory::DeviceBuffer<int32_t> d_num_detections;
    memory::DeviceBuffer<float> d_detection_boxes;
    memory::DeviceBuffer<float> d_detection_scores;
    memory::DeviceBuffer<int32_t> d_detection_classes;

    // EfficientNMS_TRT output pinned host buffers (for async readback)
    memory::HostPinnedBuffer<int32_t> h_num_detections;
    memory::HostPinnedBuffer<float> h_detection_boxes;
    memory::HostPinnedBuffer<float> h_detection_scores;
    memory::HostPinnedBuffer<int32_t> h_detection_classes;

    preprocess::AffineMatrix affine_matrix;
    preprocess::NormParams norm_params;
    bool is_busy{false};
};

/**
 * @brief High-Throughput Double-Buffered Video Inference Pipeline.
 * 
 * Implements ping-pong CUDA streams to overlap:
 *   [Stream 0] PCIe Host->Device DMA Transfer & Fused CUDA Preprocessing (Frame t+1)
 *   with
 *   [Stream 1] Tensor Core TensorRT Inference Execution (Frame t)
 * 
 * Completely eliminates GPU starvation bubbles and maximizes frame processing rate (FPS).
 */
class DoubleBufferedPipeline {
public:
    DoubleBufferedPipeline(
        std::shared_ptr<engine::TensorRTEngine> engine,
        int raw_width,
        int raw_height,
        int model_width = 640,
        int model_height = 640,
        int max_boxes = 300
    ) : engine_(std::move(engine)),
        raw_width_(raw_width),
        raw_height_(raw_height),
        model_width_(model_width),
        model_height_(model_height),
        max_boxes_(max_boxes),
        active_slot_idx_(0) {

        size_t raw_bytes = static_cast<size_t>(raw_width) * raw_height * 3;
        size_t input_tensor_elements = static_cast<size_t>(3) * model_height * model_width;

        // Initialize 2 ping-pong slots
        for (int i = 0; i < 2; ++i) {
            PipelineSlot& slot = slots_[i];
            slot.slot_id = i;
            CUDA_CHECK(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&slot.completion_event, cudaEventDisableTiming));

            slot.h_raw_frame.resize(raw_bytes);
            slot.d_raw_frame.resize(raw_bytes);
            slot.d_input_tensor.resize(input_tensor_elements);

            slot.d_num_detections.resize(1);
            slot.d_detection_boxes.resize(max_boxes * 4);
            slot.d_detection_scores.resize(max_boxes);
            slot.d_detection_classes.resize(max_boxes);

            slot.h_num_detections.resize(1);
            slot.h_detection_boxes.resize(max_boxes * 4);
            slot.h_detection_scores.resize(max_boxes);
            slot.h_detection_classes.resize(max_boxes);

            slot.affine_matrix.compute_letterbox(raw_width, raw_height, model_width, model_height);
            slot.is_busy = false;
        }
    }

    ~DoubleBufferedPipeline() {
        for (int i = 0; i < 2; ++i) {
            if (slots_[i].stream) {
                cudaStreamSynchronize(slots_[i].stream);
                cudaStreamDestroy(slots_[i].stream);
            }
            if (slots_[i].completion_event) {
                cudaEventDestroy(slots_[i].completion_event);
            }
        }
    }

    /**
     * @brief Gets a pointer to the active slot's pinned host buffer to copy the next camera frame.
     */
    uint8_t* get_next_input_host_ptr() {
        PipelineSlot& slot = slots_[active_slot_idx_];
        // If the slot is currently busy with a previous iteration, wait for it to finish
        if (slot.is_busy) {
            CUDA_CHECK(cudaStreamSynchronize(slot.stream));
            slot.is_busy = false;
        }
        return slot.h_raw_frame.get();
    }

    /**
     * @brief Asynchronously enqueues the current frame into the pipeline.
     * Launches:
     *   1. Asynchronous PCIe transfer (cudaMemcpyAsync)
     *   2. Fused CUDA preprocessing kernel (launch_fused_preprocess_kernel)
     *   3. TensorRT asynchronous execution (enqueue_async)
     *   4. Asynchronous D2H readback of detections
     */
    void submit_frame_async() {
        PipelineSlot& slot = slots_[active_slot_idx_];

        // 1. Asynchronous PCIe Host-to-Device transfer
        CUDA_CHECK(cudaMemcpyAsync(
            slot.d_raw_frame.get(),
            slot.h_raw_frame.get(),
            slot.h_raw_frame.size_bytes(),
            cudaMemcpyHostToDevice,
            slot.stream
        ));

        // 2. Fused CUDA Preprocessing Kernel
        preprocess::launch_fused_preprocess_kernel(
            slot.d_raw_frame.get(),
            raw_width_,
            raw_height_,
            slot.d_input_tensor.get(),
            model_width_,
            model_height_,
            slot.affine_matrix,
            slot.norm_params,
            slot.stream
        );

        // 3. Bind Tensor Addresses
        engine_->set_tensor_address("images", slot.d_input_tensor.get());
        engine_->set_tensor_address("num_detections", slot.d_num_detections.get());
        engine_->set_tensor_address("detection_boxes", slot.d_detection_boxes.get());
        engine_->set_tensor_address("detection_scores", slot.d_detection_scores.get());
        engine_->set_tensor_address("detection_classes", slot.d_detection_classes.get());

        // 4. Enqueue Inference on Stream
        engine_->enqueue_async(slot.stream);

        // 5. Asynchronous Device-to-Host transfer for results
        CUDA_CHECK(cudaMemcpyAsync(slot.h_num_detections.get(), slot.d_num_detections.get(), sizeof(int32_t), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_boxes.get(), slot.d_detection_boxes.get(), max_boxes_ * 4 * sizeof(float), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_scores.get(), slot.d_detection_scores.get(), max_boxes_ * sizeof(float), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_classes.get(), slot.d_detection_classes.get(), max_boxes_ * sizeof(int32_t), cudaMemcpyDeviceToHost, slot.stream));

        CUDA_CHECK(cudaEventRecord(slot.completion_event, slot.stream));
        slot.is_busy = true;

        // Toggle ping-pong active slot index (0 -> 1 -> 0)
        active_slot_idx_ = 1 - active_slot_idx_;
    }

    /**
     * @brief Collects detection results from the previously submitted slot.
     */
    std::vector<Detection> collect_results() {
        // The other slot is the one currently finishing
        int prev_slot_idx = 1 - active_slot_idx_;
        PipelineSlot& slot = slots_[prev_slot_idx];

        if (!slot.is_busy) {
            return {};
        }

        CUDA_CHECK(cudaStreamSynchronize(slot.stream));
        slot.is_busy = false;

        int num_dets = slot.h_num_detections[0];
        num_dets = std::min(num_dets, max_boxes_);

        std::vector<Detection> results;
        results.reserve(num_dets);

        for (int i = 0; i < num_dets; ++i) {
            Detection det;
            // Map box coordinates back from letterboxed 640x640 to original camera resolution
            float bx1 = slot.h_detection_boxes[i * 4 + 0];
            float by1 = slot.h_detection_boxes[i * 4 + 1];
            float bx2 = slot.h_detection_boxes[i * 4 + 2];
            float by2 = slot.h_detection_boxes[i * 4 + 3];

            // Apply inverse affine matrix to un-letterbox
            det.x1 = slot.affine_matrix.v[0] * bx1 + slot.affine_matrix.v[2];
            det.y1 = slot.affine_matrix.v[4] * by1 + slot.affine_matrix.v[5];
            det.x2 = slot.affine_matrix.v[0] * bx2 + slot.affine_matrix.v[2];
            det.y2 = slot.affine_matrix.v[4] * by2 + slot.affine_matrix.v[5];

            det.score = slot.h_detection_scores[i];
            det.class_id = slot.h_detection_classes[i];
            results.push_back(det);
        }

        return results;
    }

private:
    std::shared_ptr<engine::TensorRTEngine> engine_;
    int raw_width_;
    int raw_height_;
    int model_width_;
    int model_height_;
    int max_boxes_;

    PipelineSlot slots_[2];
    int active_slot_idx_;
};

} // namespace edge_ai::pipeline
