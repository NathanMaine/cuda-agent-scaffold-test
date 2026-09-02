#include <cuda_runtime.h>

// Tiled kernel: each block computes a 16x16 tile of output for one (n, co).
// For each ci, we load the needed input region into shared memory.
// With stride=5, dilation=2, K=3, padding=1:
// For output tile [ho0, ho0+16) x [wo0, wo0+16):
//   ih range: roughly [ho0/5, (ho0+16)/5 + 1] -> about 5-6 rows
//   iw range: roughly [wo0/5, (wo0+16)/5 + 1] -> about 5-6 cols
// So for each ci, we need about 6x6 = 36 input values. Very small!

#define TILE 16
#define BLOCK_SIZE 256

__global__ void conv_transpose2d_tiled(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Grid: (W_out/TILE, H_out/TILE, N*C_out)
    int tile_wo = blockIdx.x * TILE;
    int tile_ho = blockIdx.y * TILE;
    int nc = blockIdx.z;
    int co = nc % C_out;
    int n = nc / C_out;

    int tid = threadIdx.x;
    int local_ho = tid / TILE;
    int local_wo = tid % TILE;
    int ho = tile_ho + local_ho;
    int wo = tile_wo + local_wo;

    if (ho >= H_out || wo >= W_out) return;

    // For this output tile, compute the input region needed
    // ih = (ho + padding - kh*dilation) / stride
    // Min ih: (tile_ho + padding - (K-1)*dilation + stride - 1) / stride, clamped to 0
    // Max ih: (tile_ho + TILE - 1 + padding) / stride + 1, clamped to H_in
    int ih_min = (tile_ho + padding - (K-1)*dilation + stride - 1) / stride;
    if (ih_min < 0) ih_min = 0;
    int ih_max = (tile_ho + TILE - 1 + padding) / stride + 1;
    if (ih_max > H_in) ih_max = H_in;

    int iw_min = (tile_wo + padding - (K-1)*dilation + stride - 1) / stride;
    if (iw_min < 0) iw_min = 0;
    int iw_max = (tile_wo + TILE - 1 + padding) / stride + 1;
    if (iw_max > W_in) iw_max = W_in;

    int in_h = ih_max - ih_min;
    int in_w = iw_max - iw_min;

    // Shared memory for input tile (one ci at a time)
    // Max in_h, in_w is about 6-7 for our parameters
    // Use a fixed size to avoid dynamic shared memory
    const int SMEM_H = 16;
    const int SMEM_W = 16;
    __shared__ float smem[SMEM_H * SMEM_W];

    float sum = 0.0f;

    for (int ci = 0; ci < C_in; ci++) {
        // Load input tile into shared memory
        // Total elements: in_h * in_w (at most 16*16=256, fits in one block of 256 threads)
        for (int t = tid; t < in_h * in_w; t += BLOCK_SIZE) {
            int sh = t / in_w;
            int sw = t % in_w;
            int gi_h = ih_min + sh;
            int gi_w = iw_min + sw;
            if (gi_h < H_in && gi_w < W_in) {
                smem[sh * SMEM_W + sw] = input[(n * C_in + ci) * H_in * W_in + gi_h * W_in + gi_w];
            } else {
                smem[sh * SMEM_W + sw] = 0.0f;
            }
        }
        __syncthreads();

        // Compute contribution from this ci
        for (int kh = 0; kh < K; kh++) {
            int rem_h = ho + padding - kh * dilation;
            if (rem_h < 0 || rem_h % stride != 0) continue;
            int ih = rem_h / stride;
            if (ih < ih_min || ih >= ih_max) continue;
            int sh = ih - ih_min;
            for (int kw = 0; kw < K; kw++) {
                int rem_w = wo + padding - kw * dilation;
                if (rem_w < 0 || rem_w % stride != 0) continue;
                int iw = rem_w / stride;
                if (iw < iw_min || iw >= iw_max) continue;
                int sw = iw - iw_min;
                float in_val = smem[sh * SMEM_W + sw];
                float w_val = weight[(ci * C_out + co) * K * K + kh * K + kw];
                sum += in_val * w_val;
            }
        }
        __syncthreads();
    }

    output[((n * C_out + co) * H_out + ho) * W_out + wo] = sum;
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
    dim3 grid((W_out + TILE - 1) / TILE, (H_out + TILE - 1) / TILE, N * C_out);
    conv_transpose2d_tiled<<<grid, BLOCK_SIZE, 0, stream>>>(
        input, weight, output,
        N, C_in, C_out, H_in, W_in, H_out, W_out,
        K, stride, padding, dilation
    );
}
