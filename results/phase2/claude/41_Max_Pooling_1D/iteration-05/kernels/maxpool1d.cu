#include <cuda_runtime.h>
#include <float.h>

__global__ __launch_bounds__(512, 4)
void maxpool1d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int input_length,
    const int output_length,
    const int padding
) {
    __shared__ float smem[533];

    const int bc = blockIdx.y;
    const int tile_start = blockIdx.x * 512;
    const int tid = threadIdx.x;

    const float* __restrict__ in_ptr = input + bc * input_length;
    float* __restrict__ out_ptr = output + bc * output_length;
    const int in_base = tile_start - padding;

    // Load 512 elements - all threads participate, fully coalesced
    {
        const int idx = in_base + tid;
        smem[tid] = ((unsigned)idx < (unsigned)input_length) ? __ldg(in_ptr + idx) : -FLT_MAX;
    }
    // Load remaining 21 halo elements
    if (tid < 21) {
        const int idx = in_base + 512 + tid;
        smem[512 + tid] = ((unsigned)idx < (unsigned)input_length) ? __ldg(in_ptr + idx) : -FLT_MAX;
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
    int num_tiles = (output_length + 511) / 512;
    dim3 grid(num_tiles, batch_channels);
    dim3 block(512);

    maxpool1d_kernel<<<grid, block, 0, stream>>>(
        input, output, input_length, output_length, padding
    );
}
