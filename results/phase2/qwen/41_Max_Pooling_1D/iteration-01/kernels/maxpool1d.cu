#include <cuda_runtime.h>
#include <float.h>

__global__ void maxpool1d_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * out_len;
    
    for (int i = idx; i < total; i += blockDim.x * gridDim.x) {
        int out_pos = i % out_len;
        int ch = (i / out_len) % channels;
        int b = i / (out_len * channels);
        
        int in_start = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = in_start + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                float val = input[(b * channels + ch) * seq_len + in_pos];
                if (val > max_val) max_val = val;
            }
        }
        
        output[i] = max_val;
    }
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
    cudaStream_t stream
) {
    int total = batch * channels * out_len;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    if (grid_size > 65535) grid_size = 65535;
    
    maxpool1d_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch, channels, seq_len, out_len,
        kernel_size, stride, padding, dilation
    );
}
