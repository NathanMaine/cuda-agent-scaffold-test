#include <cuda_runtime.h>
#include <float.h>

// Fast path: no bounds checking (inner tiles where all indices are valid)
__global__ __launch_bounds__(256, 8)
void maxpool1d_inner(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int input_length,
    const int output_length,
    const int padding,
    const int safe_tile_start,
    const int safe_tile_end
) {
    __shared__ float smem[277];

    const int tile_idx = blockIdx.x + safe_tile_start;
    const int bc = blockIdx.y;
    const int tile_start = tile_idx * 256;
    const int tid = threadIdx.x;

    const float* __restrict__ in_ptr = input + bc * input_length;
    float* __restrict__ out_ptr = output + bc * output_length;
    const int in_base = tile_start - padding;

    // No bounds checking needed - all indices guaranteed valid
    smem[tid] = __ldg(in_ptr + in_base + tid);
    if (tid < 21) {
        smem[256 + tid] = __ldg(in_ptr + in_base + 256 + tid);
    }

    __syncthreads();

    const int out_idx = tile_start + tid;
    if (out_idx < output_length) {
        const float m01 = fmaxf(smem[tid], smem[tid + 3]);
        const float m23 = fmaxf(smem[tid + 6], smem[tid + 9]);
        const float m45 = fmaxf(smem[tid + 12], smem[tid + 15]);
        const float m67 = fmaxf(smem[tid + 18], smem[tid + 21]);
        const float m0123 = fmaxf(m01, m23);
        const float m4567 = fmaxf(m45, m67);
        out_ptr[out_idx] = fmaxf(m0123, m4567);
    }
}

// Boundary path: with bounds checking (first and last tiles)
__global__ __launch_bounds__(256, 8)
void maxpool1d_boundary(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int input_length,
    const int output_length,
    const int padding,
    const int tile_idx
) {
    __shared__ float smem[277];

    const int bc = blockIdx.x;
    const int tile_start = tile_idx * 256;
    const int tid = threadIdx.x;

    const float* __restrict__ in_ptr = input + bc * input_length;
    float* __restrict__ out_ptr = output + bc * output_length;
    const int in_base = tile_start - padding;

    {
        const int idx = in_base + tid;
        smem[tid] = ((unsigned)idx < (unsigned)input_length) ? __ldg(in_ptr + idx) : -FLT_MAX;
    }
    if (tid < 21) {
        const int idx = in_base + 256 + tid;
        smem[256 + tid] = ((unsigned)idx < (unsigned)input_length) ? __ldg(in_ptr + idx) : -FLT_MAX;
    }

    __syncthreads();

    const int out_idx = tile_start + tid;
    if (out_idx < output_length) {
        const float m01 = fmaxf(smem[tid], smem[tid + 3]);
        const float m23 = fmaxf(smem[tid + 6], smem[tid + 9]);
        const float m45 = fmaxf(smem[tid + 12], smem[tid + 15]);
        const float m67 = fmaxf(smem[tid + 18], smem[tid + 21]);
        const float m0123 = fmaxf(m01, m23);
        const float m4567 = fmaxf(m45, m67);
        out_ptr[out_idx] = fmaxf(m0123, m4567);
    }
}

extern "C" void maxpool1d_launcher(
    const float* input,
    float* output,
    int batch_channels,
    int input_length,
    int output_length,
    int padding,
    cudaStream_t stream
) {
    int num_tiles = (output_length + 255) / 256;
    // Effective kernel = dilation*(kernel_size-1)+1 = 3*7+1 = 22
    // Safe range: tile where in_base >= 0 AND in_base+276 < input_length
    // in_base = tile_idx*256 - padding
    // tile_idx*256 - padding >= 0 => tile_idx >= ceil(padding/256) = 1 (for padding=4)
    // tile_idx*256 - padding + 276 < input_length => tile_idx < (input_length + padding - 276) / 256
    int safe_start = (padding + 255) / 256;  // = 1
    int safe_end_val = (input_length + padding - 277) / 256 + 1;
    if (safe_end_val > num_tiles) safe_end_val = num_tiles;

    // Launch boundary kernels for first tile (tile 0)
    if (safe_start > 0) {
        maxpool1d_boundary<<<batch_channels, 256, 0, stream>>>(
            input, output, input_length, output_length, padding, 0
        );
    }

    // Launch inner kernel for safe tiles
    int inner_tiles = safe_end_val - safe_start;
    if (inner_tiles > 0) {
        dim3 grid(inner_tiles, batch_channels);
        maxpool1d_inner<<<grid, 256, 0, stream>>>(
            input, output, input_length, output_length, padding,
            safe_start, safe_end_val
        );
    }

    // Launch boundary kernel for last tile (if different from first and not covered by inner)
    if (safe_end_val < num_tiles) {
        maxpool1d_boundary<<<batch_channels, 256, 0, stream>>>(
            input, output, input_length, output_length, padding,
            num_tiles - 1
        );
    }
}