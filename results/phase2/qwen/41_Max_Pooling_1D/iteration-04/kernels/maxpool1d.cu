#include <cuda_runtime.h>
#include <float.h>

// Gather approach: each thread computes one or more output positions
// 2D grid: blockIdx.x = (batch*channel), blockIdx.y = chunk within row

__global__ void maxpool1d_2d(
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
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int out_start = blockIdx.y * blockDim.x;
    int out_end = min(out_start + blockDim.x, out_len);
    
    int tid = threadIdx.x;
    
    for (int out_pos = out_start + tid; out_pos < out_end; out_pos += blockDim.x) {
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
        
        out_row[out_pos] = max_val;
    }
}

// Vectorized: each thread handles 4 consecutive outputs
// Better L2 cache utilization since consecutive threads read nearby memory

__global__ void maxpool1d_vec4(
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
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    int total_vec = (out_len + 3) / 4;
    
    for (int v = tid; v < total_vec; v += nthreads) {
        int out_start = v * 4;
        int out_end = min(out_start + 4, out_len);
        
        // Load input values needed for these 4 outputs
        // For stride=1, dilation=3, kernel=8:
        // output[i] needs input[i-4], input[i-1], input[i+2], input[i+5], input[i+8], input[i+11], input[i+14], input[i+17]
        // 4 outputs need input from (out_start-4) to (out_end-1+17) = out_start+20
        // Total: 25 values
        int in_begin = out_start * stride - padding;
        int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
        int in_len = in_end - in_begin + 1;
        
        float vals[28];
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
        for (int o = 0; o < 4; o++) {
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
}

// 2D grid with vec4: more parallelism
__global__ void maxpool1d_vec4_2d(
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
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int vec_start = blockIdx.y * blockDim.x;
    int vec_end = min(vec_start + blockDim.x, (out_len + 3) / 4);
    
    int tid = threadIdx.x;
    
    for (int v = vec_start + tid; v < vec_end; v += blockDim.x) {
        int out_start = v * 4;
        int out_end = min(out_start + 4, out_len);
        
        int in_begin = out_start * stride - padding;
        int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
        int in_len = in_end - in_begin + 1;
        
        float vals[28];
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
        for (int o = 0; o < 4; o++) {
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
    int total_bc = batch * channels;
    
    if (config == 0) {
        // 2D grid: split rows into chunks of 256
        int block_size = 256;
        int chunks = (out_len + block_size - 1) / block_size;
        dim3 grid(total_bc, chunks);
        maxpool1d_2d<<<grid, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // Vec4: one block per row
        int block_size = 256;
        maxpool1d_vec4<<<total_bc, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 2) {
        // Vec4 with 2D grid
        int block_size = 256;
        int total_vec = (out_len + 3) / 4;
        int chunks = (total_vec + block_size - 1) / block_size;
        dim3 grid(total_bc, chunks);
        maxpool1d_vec4_2d<<<grid, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else {
        // 2D grid with 512 threads
        int block_size = 512;
        int chunks = (out_len + block_size - 1) / block_size;
        dim3 grid(total_bc, chunks);
        maxpool1d_2d<<<grid, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
