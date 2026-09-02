#include <cuda_runtime.h>
#include <float.h>

#define BLOCK_SIZE 256
#define OUTPUTS_PER_THREAD 4
#define TILE_SIZE (BLOCK_SIZE * OUTPUTS_PER_THREAD)  // 1024
#define HALO 21
#define SMEM_SIZE (TILE_SIZE + HALO)  // 1045

__global__ void maxpool1d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int input_length,
    int output_length,
    int padding
) {
    __shared__ float smem[SMEM_SIZE];

    const int bc = blockIdx.y;
    const int tile_start = blockIdx.x * TILE_SIZE;
    const int tid = threadIdx.x;

    const float* in_ptr = input + (long long)bc * input_length;
    float* out_ptr = output + (long long)bc * output_length;

    const int in_base = tile_start - padding;

    // Cooperative load into shared memory
    #pragma unroll
    for (int i = tid; i < SMEM_SIZE; i += BLOCK_SIZE) {
        int in_idx = in_base + i;
        smem[i] = (in_idx >= 0 && in_idx < input_length) ? __ldg(&in_ptr[in_idx]) : -FLT_MAX;
    }

    __syncthreads();

    // Each thread processes 4 outputs (interleaved for coalesced writes & no bank conflicts)
    #pragma unroll
    for (int j = 0; j < OUTPUTS_PER_THREAD; j++) {
        int local_idx = tid + j * BLOCK_SIZE;
        int out_idx = tile_start + local_idx;
        if (out_idx < output_length) {
            float v0 = smem[local_idx];
            float v1 = smem[local_idx + 3];
            float v2 = smem[local_idx + 6];
            float v3 = smem[local_idx + 9];
            float v4 = smem[local_idx + 12];
            float v5 = smem[local_idx + 15];
            float v6 = smem[local_idx + 18];
            float v7 = smem[local_idx + 21];

            float m01 = fmaxf(v0, v1);
            float m23 = fmaxf(v2, v3);
            float m45 = fmaxf(v4, v5);
            float m67 = fmaxf(v6, v7);
            float m0123 = fmaxf(m01, m23);
            float m4567 = fmaxf(m45, m67);

            out_ptr[out_idx] = fmaxf(m0123, m4567);
        }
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
    dim3 block(BLOCK_SIZE);

    maxpool1d_kernel<<<grid, block, 0, stream>>>(
        input, output, input_length, output_length, padding
    );
}
