#include <cuda_runtime.h>

// Tiled approach: each block computes a TILE_H x TILE_W tile of output for one (n, co).
// We cache the input region needed in shared memory.
// For stride=5, dilation=2, K=3: output tile of 16x16 needs input region of about
// (16*5 + 2*2 + 1) / 5 + 1 ≈ 18 in H and similar in W. Let's be safe and use a larger region.

// Actually, let's think about this differently. The key insight is:
// For a given output position (ho, wo), the input position is:
//   ih = (ho + padding - kh*dilation) / stride  (if divisible)
//   iw = (wo + padding - kw*dilation) / stride  (if divisible)

// With stride=5, dilation=2, K=3, padding=1:
// For kh=0: ih = (ho+1)/5, valid if (ho+1)%5==0
// For kh=1: ih = (ho-1)/5, valid if (ho-1)%5==0  -> ho%5==1
// For kh=2: ih = (ho-3)/5, valid if (ho-3)%5==0  -> ho%5==3

// So for each output row ho, at most 1 of the 3 kh values is valid.
// Similarly for columns.

// This means each output pixel needs at most 1 input pixel per ci channel.
// Total FLOPs per output pixel: C_in * 1 = 32 (not 288!)

// The issue is memory access pattern. Let me try a different tiling:
// Each thread computes one output pixel, but we organize the grid so that
// consecutive threads access consecutive input pixels.

// Better idea: use the scatter approach but avoid atomics by having each thread
// accumulate over all ci for a fixed (n, co, ho, wo) and write once.
// The problem with the direct approach is that input accesses are scattered.

// Let me try: for each (n, ci), process all (ih, iw) and scatter to outputs.
// Use a separate output buffer per ci, then sum. No, that's too much memory.

// Best approach: shared memory tiling.
// Block computes TILE_H x TILE_W output pixels for one (n, co).
// Load the needed input tile into shared memory (for all ci).

#define TILE_H 16
#define TILE_W 16
#define BLOCK_SIZE 256

// For a tile of output [ho0, ho0+TILE_H) x [wo0, wo0+TILE_W),
// the needed input region is:
// ih range: from (ho0 + padding - (K-1)*dilation) / stride to (ho0+TILE_H-1 + padding) / stride
// Let's compute bounds conservatively.

__global__ void conv_transpose2d_tiled_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Grid: (W_out/TILE_W, H_out/TILE_H, N*C_out)
    int tile_wo = blockIdx.x * TILE_W;
    int tile_ho = blockIdx.y * TILE_H;
    int nc = blockIdx.z;
    int co = nc % C_out;
    int n = nc / C_out;

    // Compute input region needed for this output tile
    // For output ho in [tile_ho, tile_ho+TILE_H), the input ih satisfies:
    // ih = (ho + padding - kh*dilation) / stride for some kh in [0,K)
    // Min ih: (tile_ho + padding - (K-1)*dilation) / stride (floor)
    // Max ih: (tile_ho + TILE_H - 1 + padding) / stride (ceil)
    int ih_min = (tile_ho + padding - (K-1)*dilation + stride - 1) / stride;
    if (ih_min < 0) ih_min = 0;
    int ih_max = (tile_ho + TILE_H - 1 + padding) / stride + 1;
    if (ih_max > H_in) ih_max = H_in;

    int iw_min = (tile_wo + padding - (K-1)*dilation + stride - 1) / stride;
    if (iw_min < 0) iw_min = 0;
    int iw_max = (tile_wo + TILE_W - 1 + padding) / stride + 1;
    if (iw_max > W_in) iw_max = W_in;

    int in_h = ih_max - ih_min;
    int in_w = iw_max - iw_min;

    // Shared memory: [C_in][in_h][in_w] - this could be large
    // C_in=32, in_h~20, in_w~20 -> 32*20*20 = 12800 floats = 50KB. Too much for one block.
    // Let's process one ci at a time, accumulating into registers.

    // Each thread handles one output pixel in the tile
    int tid = threadIdx.x;
    int local_ho = tid / TILE_W;
    int local_wo = tid % TILE_W;
    int ho = tile_ho + local_ho;
    int wo = tile_wo + local_wo;

    if (ho >= H_out || wo >= W_out) return;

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

    output[((n * C_out + co) * H_out + ho) * W_out + wo] = sum;
}

// Even better: use shared memory to cache weight for one ci at a time.
// And process multiple output pixels per thread to amortize weight loads.

__global__ void conv_transpose2d_optimized_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Each thread computes multiple output pixels (a column of TILE_H outputs)
    // to improve weight reuse. Grid: (W_out, H_out/TILE_H, N*C_out)
    // Actually let's just do: each thread = one output pixel, but use __ldg for weight
    // and hope L2 cache helps.

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int wo = idx % W_out;
    int ho = (idx / W_out) % H_out;
    int co = (idx / (W_out * H_out)) % C_out;
    int n  = idx / (W_out * H_out * C_out);

    float sum = 0.0f;

    for (int ci = 0; ci < C_in; ci++) {
        // Precompute input base for this (n, ci)
        const float* in_base = input + (n * C_in + ci) * H_in * W_in;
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
                float in_val = __ldg(in_base + ih * W_in + iw);
                float w_val = __ldg(&weight[((ci * C_out + co) * K + kh) * K + kw]);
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
        // Tiled
        dim3 grid((W_out + TILE_W - 1) / TILE_W, (H_out + TILE_H - 1) / TILE_H, N * C_out);
        conv_transpose2d_tiled_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    } else {
        // Optimized direct with __ldg
        int total = N * C_out * H_out * W_out;
        int block_size = 256;
        int grid_size = (total + block_size - 1) / block_size;
        conv_transpose2d_optimized_kernel<<<grid_size, block_size, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    }
}
