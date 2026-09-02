#include <cuda_runtime.h>

// Optimized approach: each thread block handles a tile of output pixels for one (n, co) pair.
// We cache the relevant input region in shared memory.
// For stride=5, dilation=2, K=3: each output pixel maps to at most 1 input pixel per (kh,kw).
// So for a tile of output pixels, we need a small input region.

// Strategy: For each (n, co), process a row of output pixels.
// Each thread computes one output pixel, but we organize so that input reads are coalesced.

// Better approach: iterate over input pixels and scatter to outputs.
// For each input pixel (n, ci, ih, iw), it contributes to output positions:
//   ho = ih * stride - padding + kh * dilation  for kh in [0, K)
//   wo = iw * stride - padding + kw * dilation  for kw in [0, K)
// Each such output gets: input[n][ci][ih][iw] * weight[ci][co][kh][kw]
// Since multiple ci values contribute to the same output, we need atomicAdd or a two-pass approach.

// With C_in=32, using atomicAdd on float is acceptable.

__global__ void conv_transpose2d_scatter_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Each thread handles one input pixel (n, ci, ih, iw)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_in = N * C_in * H_in * W_in;
    if (idx >= total_in) return;

    int iw = idx % W_in;
    int ih = (idx / W_in) % H_in;
    int ci = (idx / (W_in * H_in)) % C_in;
    int n  = idx / (W_in * H_in * C_in);

    float in_val = input[idx];

    for (int kh = 0; kh < K; kh++) {
        int ho = ih * stride - padding + kh * dilation;
        if (ho < 0 || ho >= H_out) continue;
        for (int kw = 0; kw < K; kw++) {
            int wo = iw * stride - padding + kw * dilation;
            if (wo < 0 || wo >= W_out) continue;
            for (int co = 0; co < C_out; co++) {
                float w_val = weight[((ci * C_out + co) * K + kh) * K + kw];
                float* out_ptr = output + ((n * C_out + co) * H_out + ho) * W_out + wo;
                atomicAdd(out_ptr, in_val * w_val);
            }
        }
    }
}

// Alternative: direct kernel with better structure.
// Each thread computes one output pixel. We improve by having threads in a warp
// access consecutive output pixels (coalesced writes) and the input accesses
// will be somewhat scattered but bounded.

__global__ void conv_transpose2d_direct_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int wo = idx % W_out;
    int ho = (idx / W_out) % H_out;
    int co = (idx / (W_out * H_out)) % C_out;
    int n  = idx / (W_out * H_out * C_out);

    float sum = 0.0f;

    for (int ci = 0; ci < C_in; ci++) {
        for (int kh = 0; kh < K; kh++) {
            int rem_h = ho + padding - kh * dilation;
            if (rem_h < 0 || rem_h % stride != 0) continue;
            int ih = rem_h / stride;
            if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < K; kw++) {
                int rem_w = wo + padding - kw * dilation;
                if (rem_w < 0 || rem_w % stride != 0) continue;
                int iw = rem_w / stride;
                if (iw < 0 || iw >= W_in) continue;
                float in_val = input[((n * C_in + ci) * H_in + ih) * W_in + iw];
                float w_val = weight[((ci * C_out + co) * K + kh) * K + kw];
                sum += in_val * w_val;
            }
        }
    }

    output[idx] = sum;
}

extern "C" void conv_transpose2d_launcher(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation,
    int config,
    cudaStream_t stream
) {
    if (config == 0) {
        // Scatter with atomics
        int total_in = N * C_in * H_in * W_in;
        int block_size = 256;
        int grid_size = (total_in + block_size - 1) / block_size;
        conv_transpose2d_scatter_kernel<<<grid_size, block_size, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    } else {
        // Direct
        int total = N * C_out * H_out * W_out;
        int block_size = 256;
        int grid_size = (total + block_size - 1) / block_size;
        conv_transpose2d_direct_kernel<<<grid_size, block_size, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    }
}
