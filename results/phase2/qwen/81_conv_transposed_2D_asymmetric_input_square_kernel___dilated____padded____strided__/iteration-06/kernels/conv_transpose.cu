#include <cuda_runtime.h>

// Scatter-based kernel with shared memory accumulation
// Each block processes a tile of input pixels for one (n, ci) pair.
// For each input pixel, scatter to up to K*K output positions.
// Accumulate in shared memory, then write to global.

#define IN_TILE_H 8
#define IN_TILE_W 32
#define BLOCK_SIZE 256

__global__ void conv_transpose2d_scatter_smem(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Grid: (W_in/IN_TILE_W, H_in/IN_TILE_H, N*C_in)
    int tile_iw = blockIdx.x * IN_TILE_W;
    int tile_ih = blockIdx.y * IN_TILE_H;
    int nci = blockIdx.z;
    int ci = nci % C_in;
    int n = nci / C_in;

    int tid = threadIdx.x;

    // Shared memory for output accumulation
    // Output region covered by this input tile:
    // ih in [tile_ih, tile_ih+IN_TILE_H), iw in [tile_iw, tile_iw+IN_TILE_W)
    // ho = ih*stride - padding + kh*dilation, for kh in [0,K)
    // wo = iw*stride - padding + kw*dilation, for kw in [0,K)
    // ho range: [tile_ih*stride - padding, (tile_ih+IN_TILE_H-1)*stride - padding + (K-1)*dilation]
    // wo range: [tile_iw*stride - padding, (tile_iw+IN_TILE_W-1)*stride - padding + (K-1)*dilation]

    int ho_min = tile_ih * stride - padding;
    int ho_max = (tile_ih + IN_TILE_H - 1) * stride - padding + (K-1) * dilation;
    int wo_min = tile_iw * stride - padding;
    int wo_max = (tile_iw + IN_TILE_W - 1) * stride - padding + (K-1) * dilation;

    int out_h = ho_max - ho_min + 1;
    int out_w = wo_max - wo_min + 1;

    // This could be large: out_h ~ 8*5+4 = 44, out_w ~ 32*5+4 = 164
    // 44*164 = 7216 floats per co channel. For C_out=64, that's too much.
    // We need to process one co at a time or use a smaller tile.

    // Let's use a smaller approach: each thread handles one input pixel and
    // uses atomicAdd for the scatter. But we batch by ci to reduce atomics.

    // Actually, let's try a completely different approach:
    // For each (n, co), iterate over all (ci, ih, iw) and compute the output.
    // But organize so that input reads are coalesced.

    // New strategy: for fixed (n, co, ci), the computation is:
    // out[n][co][ho][wo] += sum over (kh,kw) where valid: input[n][ci][ih][iw] * weight[ci][co][kh][kw]
    // where ih = (ho+padding-kh*dilation)/stride, iw = (wo+padding-kw*dilation)/stride

    // For fixed (n, co, ci), we can iterate over (ih, iw) and scatter.
    // Each input pixel (ih, iw) contributes to at most K*K output positions.
    // With stride=5, dilation=2, K=3: at most 1 output per (kh,kw) pair, so at most 9 outputs.
    // But actually only 1 of the 9 will be valid (due to stride constraint).

    // Let me just use atomicAdd scatter but with better organization.
    // Each thread handles one (n, ci, ih, iw) and scatters to outputs for all co.

    int total_in = N * C_in * H_in * W_in;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_in) return;

    int iw = idx % W_in;
    int ih = (idx / W_in) % H_in;
    int ci = (idx / (W_in * H_in)) % C_in;
    int n = idx / (W_in * H_in * C_in);

    float in_val = input[idx];

    for (int kh = 0; kh < K; kh++) {
        int ho = ih * stride - padding + kh * dilation;
        if (ho < 0 || ho >= H_out) continue;
        for (int kw = 0; kw < K; kw++) {
            int wo = iw * stride - padding + kw * dilation;
            if (wo < 0 || wo >= W_out) continue;
            for (int co = 0; co < C_out; co++) {
                float w_val = __ldg(&weight[((ci * C_out + co) * K + kh) * K + kw]);
                float* out_ptr = &output[((n * C_out + co) * H_out + ho) * W_out + wo];
                atomicAdd(out_ptr, in_val * w_val);
            }
        }
    }
}

// Alternative: direct kernel but with better thread organization.
// Key insight: for stride=5, dilation=2, K=3, each output pixel needs exactly
// 1 input pixel per ci (not 9). So total work per output = C_in = 32 FMAs.
// The issue is memory access pattern for input.

// Let's try: organize threads so that consecutive threads read consecutive input.
// For a fixed (n, ci, ih), consecutive iw give consecutive input addresses.
// The corresponding output addresses are: wo = iw*stride - padding + kw*dilation
// which are stride apart. Not coalesced for output writes.

// Best bet: use the direct approach but with float4 vectorization on output writes.

__global__ void conv_transpose2d_direct_v4(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    // Each thread computes 4 consecutive output pixels in W direction
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = N * C_out * H_out * (W_out / 4);
    if (idx4 >= total4) return;

    int w4 = idx4 % (W_out / 4);
    int ho = (idx4 / (W_out / 4)) % H_out;
    int co = (idx4 / (W_out / 4) / H_out) % C_out;
    int n = idx4 / (W_out / 4) / H_out / C_out;

    int wo_base = w4 * 4;

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int ci = 0; ci < C_in; ci++) {
        const float* in_base = input + (n * C_in + ci) * H_in * W_in;
        for (int kh = 0; kh < K; kh++) {
            int rem_h = ho + padding - kh * dilation;
            if (rem_h < 0 || rem_h % stride != 0) continue;
            int ih = rem_h / stride;
            if (ih < 0 || ih >= H_in) continue;
            const float* in_row = in_base + ih * W_in;
            for (int kw = 0; kw < K; kw++) {
                int rem_w_base = wo_base + padding - kw * dilation;
                if (rem_w_base % stride != 0) continue;
                int iw_base = rem_w_base / stride;
                if (iw_base < 0 || iw_base + 3 >= W_in) continue;
                // Check all 4 are valid
                bool all_valid = true;
                for (int j = 0; j < 4; j++) {
                    int rem_w = wo_base + j + padding - kw * dilation;
                    if (rem_w < 0 || rem_w % stride != 0) { all_valid = false; break; }
                    int iw = rem_w / stride;
                    if (iw < 0 || iw >= W_in) { all_valid = false; break; }
                }
                if (!all_valid) continue;
                float w_val = __ldg(&weight[((ci * C_out + co) * K + kh) * K + kw]);
                for (int j = 0; j < 4; j++) {
                    int rem_w = wo_base + j + padding - kw * dilation;
                    int iw = rem_w / stride;
                    sums[j] += __ldg(&in_row[iw]) * w_val;
                }
            }
        }
    }

    // Write 4 consecutive outputs
    int out_base = ((n * C_out + co) * H_out + ho) * W_out + wo_base;
    output[out_base] = sums[0];
    output[out_base + 1] = sums[1];
    output[out_base + 2] = sums[2];
    output[out_base + 3] = sums[3];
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
        // Scatter with atomics - need zeroed output
        int total_in = N * C_in * H_in * W_in;
        int block_size = 256;
        int grid_size = (total_in + block_size - 1) / block_size;
        conv_transpose2d_scatter_smem<<<grid_size, block_size, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    } else {
        // Direct with 4-wide unroll
        int total4 = N * C_out * H_out * (W_out / 4);
        int block_size = 256;
        int grid_size = (total4 + block_size - 1) / block_size;
        conv_transpose2d_direct_v4<<<grid_size, block_size, 0, stream>>>(
            input, weight, output,
            N, C_in, C_out, H_in, W_in, H_out, W_out,
            K, stride, padding, dilation
        );
    }
}
