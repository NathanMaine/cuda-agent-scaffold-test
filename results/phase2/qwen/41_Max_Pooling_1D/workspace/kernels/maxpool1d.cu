#include <cuda_runtime.h>
#include <float.h>

__global__ void maxpool1d_flat(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= total) return;
    
    int out_pos = idx % out_len;
    int row = idx / out_len;
    
    const float* in_row = input + (size_t)row * seq_len;
    
    int base = out_pos * stride - padding;
    float max_val = -FLT_MAX;
    
    #pragma unroll
    for (int k = 0; k < kernel_size; k++) {
        int in_pos = base + k * dilation;
        if (in_pos >= 0 && in_pos < seq_len) {
            float val = in_row[in_pos];
            max_val = fmaxf(max_val, val);
        }
    }
    
    output[idx] = max_val;
}

extern "C" void maxpool1d_launcher(
    float* output,
    const float* input,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int config,
    cudaStream_t stream
) {
    int total = batch * channels * out_len;
    int block_size = 1024;
    int grid_size = (total + block_size - 1) / block_size;
    maxpool1d_flat<<<grid_size, block_size, 0, stream>>>(
        input, output, total, seq_len, out_len,
        kernel_size, stride, padding, dilation
    );
}
