#include <cuda_runtime.h>
#include <float.h>

#define TILE_SIZE 256
#define KERNEL_SIZE 8
#define DILATION 3
#define HALO ((KERNEL_SIZE - 1) * DILATION)  // 21
#define SMEM_SIZE (TILE_SIZE + HALO)  // 277

__global__ void maxpool1d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int input_length,
    int output_length,
    int padding
) {
    __shared__ float smem[SMEM_SIZE];

    int bc = blockIdx.y;  // batch * channels + channel
    int tile_start = blockIdx.x * TILE_SIZE;
    int tid = threadIdx.x;

    const float* in_ptr = input + (long long)bc * input_length;
    float* out_ptr = output + (long long)bc * output_length;

    // Shared memory covers input range [tile_start - padding, tile_start - padding + SMEM_SIZE)
    int in_base = tile_start - padding;

    // Cooperative load into shared memory
    #pragma unroll
    for (int i = tid; i < SMEM_SIZE; i += TILE_SIZE) {
        int in_idx = in_base + i;
        smem[i] = (in_idx >= 0 && in_idx < input_length) ? __ldg(&in_ptr[in_idx]) : -FLT_MAX;
    }

    __syncthreads();

    int out_idx = tile_start + tid;
    if (out_idx < output_length) {
        // Fully unrolled max over 8 dilated positions
        // smem[tid] corresponds to input position (tile_start + tid - padding)
        // which is exactly the first element of this output's window
        float v0 = smem[tid];
        float v1 = smem[tid + 3];
        float v2 = smem[tid + 6];
        float v3 = smem[tid + 9];
        float v4 = smem[tid + 12];
        float v5 = smem[tid + 15];
        float v6 = smem[tid + 18];
        float v7 = smem[tid + 21];

        float m01 = fmaxf(v0, v1);
        float m23 = fmaxf(v2, v3);
        float m45 = fmaxf(v4, v5);
        float m67 = fmaxf(v6, v7);
        float m0123 = fmaxf(m01, m23);
        float m4567 = fmaxf(m45, m67);
        float max_val = fmaxf(m0123, m4567);

        out_ptr[out_idx] = max_val;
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
    int num_tiles = (output_length + TILE_SIZE - 1) / TILE_SIZE;
    dim3 grid(num_tiles, batch_channels);
    dim3 block(TILE_SIZE);

    maxpool1d_kernel<<<grid, block, 0, stream>>>(
        input, output, input_length, output_length, padding
    );
}
