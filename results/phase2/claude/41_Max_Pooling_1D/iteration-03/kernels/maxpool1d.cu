#include <cuda_runtime.h>
#include <float.h>

__global__ __launch_bounds__(512)
void maxpool1d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int input_length,
    const int output_length,
    const int padding
) {
    const int out_idx = blockIdx.x * 512 + threadIdx.x;
    const int bc = blockIdx.y;

    if (out_idx >= output_length) return;

    const float* __restrict__ in_ptr = input + (long long)bc * input_length;
    const int base = out_idx - padding;

    float v0 = ((unsigned)base < (unsigned)input_length)       ? __ldg(in_ptr + base)      : -FLT_MAX;
    float v1 = ((unsigned)(base+3) < (unsigned)input_length)   ? __ldg(in_ptr + base + 3)  : -FLT_MAX;
    float v2 = ((unsigned)(base+6) < (unsigned)input_length)   ? __ldg(in_ptr + base + 6)  : -FLT_MAX;
    float v3 = ((unsigned)(base+9) < (unsigned)input_length)   ? __ldg(in_ptr + base + 9)  : -FLT_MAX;
    float v4 = ((unsigned)(base+12) < (unsigned)input_length)  ? __ldg(in_ptr + base + 12) : -FLT_MAX;
    float v5 = ((unsigned)(base+15) < (unsigned)input_length)  ? __ldg(in_ptr + base + 15) : -FLT_MAX;
    float v6 = ((unsigned)(base+18) < (unsigned)input_length)  ? __ldg(in_ptr + base + 18) : -FLT_MAX;
    float v7 = ((unsigned)(base+21) < (unsigned)input_length)  ? __ldg(in_ptr + base + 21) : -FLT_MAX;

    float m01 = fmaxf(v0, v1);
    float m23 = fmaxf(v2, v3);
    float m45 = fmaxf(v4, v5);
    float m67 = fmaxf(v6, v7);
    float m0123 = fmaxf(m01, m23);
    float m4567 = fmaxf(m45, m67);

    output[(long long)bc * output_length + out_idx] = fmaxf(m0123, m4567);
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
    int blocks_x = (output_length + 511) / 512;
    dim3 grid(blocks_x, batch_channels);
    dim3 block(512);

    maxpool1d_kernel<<<grid, block, 0, stream>>>(
        input, output, input_length, output_length, padding
    );
}
