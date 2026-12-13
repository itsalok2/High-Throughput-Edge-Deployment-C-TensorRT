#pragma once 

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <memory> 
#include <vector> 
#include <cuda_runtime.h>
#include "common/error_handling.hpp"
#include "memory/device_buffer.hpp"
#include "memory/host_pinned_buffer.hpp"
#include "preprocess/cuda_preprocess.cuh"
#include "engine/trt_engine.hpp"

namespace edge_ai::pipeline {

struct Detection {
    float x1,y1,x2,y2;
    float score;
    int class_id;
};

struct PipelineSlot {
    int slot_id{0};
    cudaStream_t stream{nullptr};
    cudaEvent_t completion_event{nullptr};

    memory::HostPinnedBuffer<uint8_t> h_raw_frame;
    memory::DeviceBuffer<uint8_t> d_raw_frame;
    memory::DeviceBuffer<float> d_input_tensor;
    
    memory::DeviceBuffer<int32_t> d_num_detections;
    memory::DeviceBuffer<float>   d_detection_boxes;
    memory::DeviceBuffer<float>   d_detection_scores;
    memory::DeviceBuffer<int32_t> d_detection_classes;

    memory::HostPinnedBuffer<int32_t> h_num_detections;
    memory::HostPinnedBuffer<float>   h_detection_boxes;
    memory::HostPinnedBuffer<float>   h_detection_scores;
    memory::HostPinnedBuffer<int32_t> h_detection_classes;

    preprocess::AffineMatrix affine_matrix;
    preprocess::NormParams norm_params;
    bool is_busy{false};
};

class DoubleBufferedPipeline {
public:
    DoubleBufferedPipeline(
        std::shared_ptr<engine::TensorRTEngine> engine,
        int raw_width, int raw_height,
        int model_width = 640, int model_height = 640, int max_boxes = 300
    ) : engine_(std::move(engine)), raw_width_(raw_width), raw_height_(raw_height),
        model_width_(model_width), model_height_(model_height), 
        max_boxes_(max_boxes), active_slot_idx_(0)
    {
        size_t raw_bytes = static_cast<size_t>(raw_width) * raw_height * 3;
        size_t input_elems = static_cast<size_t>(3) * model_height * model_width;

        for (int i = 0; i < 2; ++i) {
            PipelineSlot& s = slots_[i];
            s.slot_id = i;
            CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.completion_event, cudaEventDisableTiming));

            s.h_raw_frame.resize(raw_bytes);
            s.d_raw_frame.resize(raw_bytes);
            s.d_input_tensor.resize(input_elems);

            s.d_num_detections.resize(1);
            s.d_detection_boxes.resize(max_boxes * 4);
            s.d_detection_scores.resize(max_boxes);
            s.d_detection_classes.resize(max_boxes);

            s.h_num_detections.resize(1);
            s.h_detection_boxes.resize(max_boxes * 4);
            s.h_detection_scores.resize(max_boxes);
            s.h_detection_classes.resize(max_boxes);

            s.affine_matrix.compute_letterbox(raw_width, raw_height, model_width, model_height);
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&trt_done_event_, cudaEventDisableTiming));
    }

    ~DoubleBufferedPipeline() {
        for (int i = 0; i < 2; ++i) {
            if (slots_[i].stream) {
                cudaStreamSynchronize(slots_[i].stream);
                cudaStreamDestroy(slots_[i].stream);
            }
            if (slots_[i].completion_event) cudaEventDestroy(slots_[i].completion_event);
        }
        if (trt_done_event_) cudaEventDestroy(trt_done_event_);
    }

    uint8_t* get_next_input_host_ptr() {
        PipelineSlot& slot = slots_[active_slot_idx_];
        if (slot.is_busy) {
            CUDA_CHECK(cudaStreamSynchronize(slot.stream));
            slot.is_busy = false;
        }
        return slot.h_raw_frame.get();
    }

    void submit_frame_async() {
        PipelineSlot& slot = slots_[active_slot_idx_];

        // async host -> device copy 
        CUDA_CHECK(cudaMemcpyAsync(
            slot.d_raw_frame.get(), slot.h_raw_frame.get(),
            slot.h_raw_frame.size_bytes(), cudaMemcpyHostToDevice, slot.stream
        ));

        // 2. Fused CUDA Preprocess
        preprocess::launch_fused_preprocess_kernel(
            slot.d_raw_frame.get(), raw_width_, raw_height_,
            slot.d_input_tensor.get(), model_width_, model_height_,
            slot.affine_matrix, slot.norm_params, slot.stream
        );

        // 3. Serialize shared TensorRT IExecutionContext across lanes, then bind & run
        CUDA_CHECK(cudaStreamWaitEvent(slot.stream, trt_done_event_, 0));
        engine_->set_tensor_address("images", slot.d_input_tensor.get());
        engine_->set_tensor_address("num_detections", slot.d_num_detections.get());
        engine_->set_tensor_address("detection_boxes", slot.d_detection_boxes.get());
        engine_->set_tensor_address("detection_scores", slot.d_detection_scores.get());
        engine_->set_tensor_address("detection_classes", slot.d_detection_classes.get());
        engine_->enqueue_async(slot.stream);
        CUDA_CHECK(cudaEventRecord(trt_done_event_, slot.stream));

        // 4. Async Device -> Host readback
        CUDA_CHECK(cudaMemcpyAsync(slot.h_num_detections.get(), slot.d_num_detections.get(), sizeof(int32_t), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_boxes.get(), slot.d_detection_boxes.get(), max_boxes_ * 4 * sizeof(float), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_scores.get(), slot.d_detection_scores.get(), max_boxes_ * sizeof(float), cudaMemcpyDeviceToHost, slot.stream));
        CUDA_CHECK(cudaMemcpyAsync(slot.h_detection_classes.get(), slot.d_detection_classes.get(), max_boxes_ * sizeof(int32_t), cudaMemcpyDeviceToHost, slot.stream));

        CUDA_CHECK(cudaEventRecord(slot.completion_event, slot.stream));
        slot.is_busy = true;
        active_slot_idx_ = 1 - active_slot_idx_; // Ping-pong flip: 0 <-> 1

    }

    std::vector<Detection> collect_results() {
        return collect_slot(active_slot_idx_); // Older in-flight slot after flip
    }

    std::vector<Detection> flush_last() {
        return collect_slot(1 - active_slot_idx_); // Final frame after loop ends
    }

private:
    std::vector<Detection> collect_slot(int slot_idx) {
        PipelineSlot& slot = slots_[slot_idx];
        if (!slot.is_busy) return {};

        CUDA_CHECK(cudaStreamSynchronize(slot.stream));
        slot.is_busy = false;

        int num_dets = std::min(slot.h_num_detections[0], max_boxes_);
        std::vector<Detection> results;
        results.reserve(num_dets);

        for (int i = 0; i < num_dets; ++i) {
            Detection det;
            float bx1 = slot.h_detection_boxes[i * 4 + 0];
            float by1 = slot.h_detection_boxes[i * 4 + 1];
            float bx2 = slot.h_detection_boxes[i * 4 + 2];
            float by2 = slot.h_detection_boxes[i * 4 + 3];

            // Un-letterbox 640x640 coords back to original camera resolution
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
    std::shared_ptr<engine::TensorRTEngine> engine_;
    int raw_width_, raw_height_, model_width_, model_height_, max_boxes_;
    PipelineSlot slots_[2];
    int active_slot_idx_;
    cudaEvent_t trt_done_event_{nullptr};
};

}