#include "preprocess/cuda_preprocess.cuh"
#include "common/error_handling.hpp"
#include <algorithm>

namespace edge_ai::preprocess {

/**
 * @brief CUDA device kernel performing fused Letterbox, Bilinear Interpolation,
 *        BGR->RGB conversion, Normalization, and HWC->CHW transposition in a single pass.
 */
__global__ void fused_preprocess_kernel(
    const uint8_t* __restrict__ src_bgr,
    int src_w,
    int src_h,
    float* __restrict__ dst_chw,
    int dst_w,
    int dst_h,
    AffineMatrix matrix,
    NormParams norm
) {
    int dst_x = blockIdx.x * blockDim.x + threadIdx.x;
    int dst_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (dst_x >= dst_w || dst_y >= dst_h) {
        return;
    }

    // Map destination pixel (dst_x, dst_y) back to source sub-pixel coordinates (src_x, src_y)
    // using the inverse affine transformation matrix
    float src_x = matrix.v[0] * dst_x + matrix.v[1] * dst_y + matrix.v[2];
    float src_y = matrix.v[3] * dst_x + matrix.v[4] * dst_y + matrix.v[5];

    float r_val = norm.pad_value;
    float g_val = norm.pad_value;
    float b_val = norm.pad_value;

    // Check if source coordinate falls within image bounds
    if (src_x >= -0.5f && src_x < src_w - 0.5f && src_y >= -0.5f && src_y < src_h - 0.5f) {
        // High-precision Bilinear Interpolation
        int x_low = __float2int_rd(src_x);
        int y_low = __float2int_rd(src_y);
        int x_high = x_low + 1;
        int y_high = y_low + 1;

        // Weights
        float wx_high = src_x - x_low;
        float wx_low  = 1.0f - wx_high;
        float wy_high = src_y - y_low;
        float wy_low  = 1.0f - wy_high;

        // Clamp boundary coordinates
        x_low  = max(0, min(x_low,  src_w - 1));
        x_high = max(0, min(x_high, src_w - 1));
        y_low  = max(0, min(y_low,  src_h - 1));
        y_high = max(0, min(y_high, src_h - 1));

        // Fetch 4 neighboring BGR pixels
        const uint8_t* p00 = src_bgr + (y_low  * src_w + x_low)  * 3;
        const uint8_t* p01 = src_bgr + (y_low  * src_w + x_high) * 3;
        const uint8_t* p10 = src_bgr + (y_high * src_w + x_low)  * 3;
        const uint8_t* p11 = src_bgr + (y_high * src_w + x_high) * 3;

        // Bilinear blend for Blue, Green, Red
        float b_raw = wy_low  * (wx_low * p00[0] + wx_high * p01[0]) +
                      wy_high * (wx_low * p10[0] + wx_high * p11[0]);

        float g_raw = wy_low  * (wx_low * p00[1] + wx_high * p01[1]) +
                      wy_high * (wx_low * p10[1] + wx_high * p11[1]);

        float r_raw = wy_low  * (wx_low * p00[2] + wx_high * p01[2]) +
                      wy_high * (wx_low * p10[2] + wx_high * p11[2]);

        // Normalize: dst = (val * scale - mean) / std
        b_val = (b_raw * norm.scale - norm.mean[0]) / norm.std[0];
        g_val = (g_raw * norm.scale - norm.mean[1]) / norm.std[1];
        r_val = (r_raw * norm.scale - norm.mean[2]) / norm.std[2];
    }

    // Write to destination in planar CHW format (RGB channel order)
    int spatial_size = dst_w * dst_h;
    int pixel_offset = dst_y * dst_w + dst_x;

    // Channel 0: Red
    dst_chw[0 * spatial_size + pixel_offset] = r_val;
    // Channel 1: Green
    dst_chw[1 * spatial_size + pixel_offset] = g_val;
    // Channel 2: Blue
    dst_chw[2 * spatial_size + pixel_offset] = b_val;
}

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
) {
    // 32x32 block (1024 threads per block - optimal for GPU occupancy)
    dim3 block_dim(32, 32);
    dim3 grid_dim(
        (dst_w + block_dim.x - 1) / block_dim.x,
        (dst_h + block_dim.y - 1) / block_dim.y
    );

    fused_preprocess_kernel<<<grid_dim, block_dim, 0, stream>>>(
        src_bgr,
        src_w,
        src_h,
        dst_chw,
        dst_w,
        dst_h,
        matrix,
        norm
    );

    CUDA_CHECK_LAST();
}

} // namespace edge_ai::preprocess
