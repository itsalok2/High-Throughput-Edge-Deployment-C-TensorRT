#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace edge_ai::preprocess {

/**
 * @brief Affine transformation matrix used for inverse mapping in letterbox resizing.
 */
struct AffineMatrix {
    float v[6]; // 2x3 affine matrix: [scale_x, 0, trans_x, 0, scale_y, trans_y]

    __host__ __device__ void compute_letterbox(
        int src_w, int src_h,
        int dst_w, int dst_h
    ) {
        float scale = fminf(static_cast<float>(dst_w) / src_w, static_cast<float>(dst_h) / src_h);
        float ox = (dst_w - scale * src_w) * 0.5f;
        float oy = (dst_h - scale * src_h) * 0.5f;

        // Forward transform: [x_dst, y_dst] = [scale * x_src + ox, scale * y_src + oy]
        // Inverse transform: [x_src, y_src] = [(x_dst - ox) / scale, (y_dst - oy) / scale]
        v[0] = 1.0f / scale; // inv scale x
        v[1] = 0.0f;
        v[2] = -ox / scale;  // inv trans x
        v[3] = 0.0f;
        v[4] = 1.0f / scale; // inv scale y
        v[5] = -oy / scale;  // inv trans y
    }
};

/**
 * @brief Parameters for image normalization (e.g. ImageNet or YOLO).
 */
struct NormParams {
    float scale{1.0f / 255.0f}; // Standard [0, 255] -> [0.0, 1.0]
    float mean[3]{0.0f, 0.0f, 0.0f};
    float std[3]{1.0f, 1.0f, 1.0f};
    float pad_value{114.0f / 255.0f}; // Standard YOLO letterbox padding value
};

/**
 * @brief Asynchronously launches the fused CUDA preprocessing kernel.
 * 
 * Fuses:
 *  1. Bilinear interpolation resizing
 *  2. Aspect-ratio preserving letterboxing
 *  3. BGR to RGB color conversion
 *  4. Normalization: dst = (src * scale - mean) / std
 *  5. Layout transformation: HWC interleaved uint8 -> CHW planar float32
 * 
 * @param src_bgr Pointer to raw input BGR uint8 image in GPU memory (size: src_w * src_h * 3)
 * @param src_w Input image width (e.g. 1920)
 * @param src_h Input image height (e.g. 1080)
 * @param dst_chw Pointer to output planar float32 buffer in GPU memory (size: 3 * dst_w * dst_h)
 * @param dst_w Model input width (e.g. 640)
 * @param dst_h Model input height (e.g. 640)
 * @param matrix Affine matrix computed via AffineMatrix::compute_letterbox
 * @param norm Normalization parameters
 * @param stream CUDA stream for non-blocking execution
 */
void launch_fused_preprocess_kernel(
    const uint8_t* src_bgr,
    int src_w,
    int src_h,
    float* dst_chw,
    int dst_w,
    int dst_h,
    const AffineMatrix& matrix,
    const NormParams& norm,
    cudaStream_t stream
);

} // namespace edge_ai::preprocess
