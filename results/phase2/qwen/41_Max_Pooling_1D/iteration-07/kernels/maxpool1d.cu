#include <cuda_runtime.h>
#include <float.h>

// Each thread processes 8 consecutive outputs, loading 29 input values total
// instead of 64 (8*8). This reduces global memory reads by ~2.2x.
// For stride=1, dilation=3, kernel=8:
// output[i] needs input[i-4], input[i-1], input[i+2], input[i+5], input[i+8], input[i+11], input[i+14], input[i+17]
// 8 consecutive outputs [i, i+7] need input from [i-4] to [i+7+17] = [i-4, i+24] = 29 values

__global__ void maxpool1d_8out(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_groups,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (g >= total_groups) return;
    
    int out_start = g * 8;
    int out_end = min(out_start + 8, out_len);
    int n_out = out_end - out_start;
    
    int row = out_start / out_len;
    const float* in_row = input + (size_t)row * seq_len;
    float* out_row = output + (size_t)row * out_len;
    
    // Load 29 input values into registers
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
    int in_len = in_end - in_begin + 1;
    
    float vals[32];
    #pragma unroll
    for (int i = 0; i < in_len; i++) {
        int pos = in_begin + i;
        if (pos >= 0 && pos < seq_len) {
            vals[i] = in_row[pos];
        } else {
            vals[i] = -FLT_MAX;
        }
    }
    
    #pragma unroll
    for (int o = 0; o < 8; o++) {
        int out_pos = out_start + o;
        if (out_pos >= out_len) break;
        
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            int idx = in_pos - in_begin;
            if (idx >= 0 && idx < in_len) {
                float val = vals[idx];
                max_val = fmaxf(max_val, val);
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// 16 outputs per thread: load 36 input values for 16 outputs
__global__ void maxpool1d_16out(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_groups,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (g >= total_groups) return;
    
    int out_start = g * 16;
    int out_end = min(out_start + 16, out_len);
    int n_out = out_end - out_start;
    
    int row = out_start / out_len;
    const float* in_row = input + (size_t)row * seq_len;
    float* out_row = output + (size_t)row * out_len;
    
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
    int in_len = in_end - in_begin + 1;
    
    float vals[40];
    #pragma unroll
    for (int i = 0; i < in_len; i++) {
        int pos = in_begin + i;
        if (pos >= 0 && pos < seq_len) {
            vals[i] = in_row[pos];
        } else {
            vals[i] = -FLT_MAX;
        }
    }
    
    #pragma unroll
    for (int o = 0; o < 16; o++) {
        int out_pos = out_start + o;
        if (out_pos >= out_len) break;
        
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            int idx = in_pos - in_begin;
            if (idx >= 0 && idx < in_len) {
                float val = vals[idx];
                max_val = fmaxf(max_val, val);
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// 32 outputs per thread: load 52 input values for 32 outputs
__global__ void maxpool1d_32out(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_groups,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (g >= total_groups) return;
    
    int out_start = g * 32;
    int out_end = min(out_start + 32, out_len);
    int n_out = out_end - out_start;
    
    int row = out_start / out_len;
    const float* in_row = input + (size_t)row * seq_len;
    float* out_row = output + (size_t)row * out_len;
    
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
    int in_len = in_end - in_begin + 1;
    
    float vals[56];
    #pragma unroll
    for (int i = 0; i < in_len; i++) {
        int pos = in_begin + i;
        if (pos >= 0 && pos < seq_len) {
            vals[i] = in_row[pos];
        } else {
            vals[i] = -FLT_MAX;
        }
    }
    
    #pragma unroll
    for (int o = 0; o < 32; o++) {
        int out_pos = out_start + o;
        if (out_pos >= out_len) break;
        
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            int idx = in_pos - in_begin;
            if (idx >= 0 && idx < in_len) {
                float val = vals[idx];
                max_val = fmaxf(max_val, val);
            }
        }
        
        out_row[out_pos] = max_val;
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
    int config,
    cudaStream_t stream
) {
    int total = batch * channels * out_len;
    
    if (config == 0) {
        // 8 outputs per thread
        int total_groups = (total + 7) / 8;
        int block_size = 256;
        int grid_size = (total_groups + block_size - 1) / block_size;
        maxpool1d_8out<<<grid_size, block_size, 0, stream>>>(
            input, output, total_groups, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // 16 outputs per thread
        int total_groups = (total + 15) / 16;
        int block_size = 256;
        int grid_size = (total_groups + block_size - 1) / block_size;
        maxpool1d_16out<<<grid_size, block_size, 0, stream>>>(
            input, output, total_groups, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 2) {
        // 32 outputs per thread
        int total_groups = (total + 31) / 32;
        int block_size = 256;
        int grid_size = (total_groups + block_size - 1) / block_size;
        maxpool1d_32out<<<grid_size, block_size, 0, stream>>>(
            input, output, total_groups, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else {
        // 8 outputs per thread with 512 block size
        int total_groups = (total + 7) / 8;
        int block_size = 512;
        int grid_size = (total_groups + block_size - 1) / block_size;
        maxpool1d_8out<<<grid_size, block_size, 0, stream>>>(
            input, output, total_groups, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
