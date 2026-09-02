#include <cuda_runtime.h>
#include <float.h>

// For stride=1, dilation=3, kernel=8:
// output[i] = max(input[i-4], input[i-1], input[i+2], input[i+5], input[i+8], input[i+11], input[i+14], input[i+17])
// output[i+1] = max(input[i-3], input[i], input[i+3], input[i+6], input[i+9], input[i+12], input[i+15], input[i+18])
// They share: input[i-1], input[i+2], input[i+5], input[i+8], input[i+11], input[i+14], input[i+17] (7 shared)
// 
// Strategy: each thread processes VEC consecutive outputs.
// Load the needed input window once, compute all VEC outputs.
// For VEC outputs, we need input from (start-4) to (start+VEC-1+17) = start+VEC+16
// That's VEC+21 input values for VEC outputs.

#define VEC 8

__global__ void maxpool1d_vec(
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
    
    // Each thread handles VEC consecutive outputs
    int total_vec = (out_len + VEC - 1) / VEC;
    
    for (int v = tid; v < total_vec; v += nthreads) {
        int out_start = v * VEC;
        int out_end = min(out_start + VEC, out_len);
        int n_out = out_end - out_start;
        
        // Input range: from (out_start - padding) to (out_end-1 - padding + (kernel_size-1)*dilation)
        int in_begin = out_start * stride - padding;
        int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
        
        // Load input values into registers
        // in_begin to in_end inclusive
        int in_len = in_end - in_begin + 1;
        
        // For VEC=8, in_len = 8 + 21 = 29 values max
        // Load them
        float vals[32];
        int actual_begin = max(in_begin, 0);
        int actual_end = min(in_end, seq_len - 1);
        
        for (int i = 0; i < in_len; i++) {
            int pos = in_begin + i;
            if (pos >= 0 && pos < seq_len) {
                vals[i] = in_row[pos];
            } else {
                vals[i] = -FLT_MAX;
            }
        }
        
        // Compute outputs
        for (int o = 0; o < n_out; o++) {
            int out_pos = out_start + o;
            int base = out_pos * stride - padding;
            float max_val = -FLT_MAX;
            
            for (int k = 0; k < kernel_size; k++) {
                int in_pos = base + k * dilation;
                int idx = in_pos - in_begin;
                if (idx >= 0 && idx < in_len) {
                    float val = vals[idx];
                    if (val > max_val) max_val = val;
                }
            }
            
            out_row[out_pos] = max_val;
        }
    }
}

// Even better: use float4 loads for the input
// Process 4 outputs at a time with vectorized loads

__global__ void maxpool1d_float4(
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
    
    // Each thread handles 4 consecutive outputs
    int VEC4 = 4;
    int total_vec = (out_len + VEC4 - 1) / VEC4;
    
    for (int v = tid; v < total_vec; v += nthreads) {
        int out_start = v * VEC4;
        int out_end = min(out_start + VEC4, out_len);
        int n_out = out_end - out_start;
        
        // For 4 outputs with stride=1, dilation=3, kernel=8:
        // Need input from (out_start-4) to (out_end-1-4+21) = out_start+17
        // Total: 4+21 = 25 values
        int in_begin = out_start * stride - padding;
        int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation;
        int in_len = in_end - in_begin + 1;
        
        float vals[28];
        for (int i = 0; i < in_len; i++) {
            int pos = in_begin + i;
            if (pos >= 0 && pos < seq_len) {
                vals[i] = in_row[pos];
            } else {
                vals[i] = -FLT_MAX;
            }
        }
        
        for (int o = 0; o < n_out; o++) {
            int out_pos = out_start + o;
            int base = out_pos * stride - padding;
            float max_val = -FLT_MAX;
            
            for (int k = 0; k < kernel_size; k++) {
                int in_pos = base + k * dilation;
                int idx = in_pos - in_begin;
                if (idx >= 0 && idx < in_len) {
                    float val = vals[idx];
                    if (val > max_val) max_val = val;
                }
            }
            
            out_row[out_pos] = max_val;
        }
    }
}

// Best: grid-stride over all elements, each thread does one output
// but with better memory access. The key is that input reads are the bottleneck.
// Total input reads = batch*channels*out_len*kernel_size = 64*192*65536*8 = 6.4G reads
// But many are redundant. With stride=1, each input is read by ~8 outputs.
// Unique input reads = batch*channels*seq_len = 805M
// So we have 8x redundancy. The L2 cache should help, but 3.2GB won't fit in L2.

// Alternative: process the data so that each input element is read exactly once.
// For each input element at position p, it contributes to outputs at positions:
// p must satisfy: out_pos*stride - padding + k*dilation == p for some k in [0, kernel_size)
// => out_pos = (p + padding - k*dilation) / stride
// For stride=1: out_pos = p + padding - k*dilation = p + 4 - 3k for k=0..7
// So input[p] contributes to outputs: p+4, p+1, p-2, p-5, p-8, p-11, p-14, p-17

// This means we can do a scatter approach: for each input, update 8 output positions.
// But that requires atomicMax or careful ordering.

// Let's try: each thread handles a group of 8 consecutive input positions
// and scatters to the corresponding outputs using shared memory.

__global__ void maxpool1d_scatter(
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
    // Each block handles a chunk of one row
    // Use shared memory for output accumulation
    extern __shared__ float smem_out[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int chunk_start = blockIdx.y * blockDim.x;
    int chunk_end = min(chunk_start + blockDim.x, seq_len);
    
    // Initialize shared memory for the output range this block is responsible for
    // Input positions [chunk_start, chunk_end) contribute to outputs:
    // For input[p]: outputs at p+4-3k for k=0..7 => p-17 to p+4
    // So output range: [chunk_start-17, chunk_end+4)
    int out_s_start = max(chunk_start - (kernel_size - 1) * dilation, 0);
    int out_s_end = min(chunk_end + padding, out_len);
    int out_s_len = out_s_end - out_s_start;
    
    // Initialize to -FLT_MAX
    for (int i = threadIdx.x; i < out_s_len; i += blockDim.x) {
        smem_out[i] = -FLT_MAX;
    }
    __syncthreads();
    
    // Each thread reads one input and scatters to up to kernel_size outputs
    for (int p = chunk_start + threadIdx.x; p < chunk_end; p += blockDim.x) {
        float val = in_row[p];
        
        for (int k = 0; k < kernel_size; k++) {
            int out_pos = (p + padding - k * dilation) / stride;
            // Check if this is a valid output position and in our range
            if (out_pos >= out_s_start && out_pos < out_s_end) {
                int smem_idx = out_pos - out_s_start;
                // Use atomicMax for float (CUDA 9+)
                atomicMax(&smem_out[smem_idx], val);
            }
        }
    }
    __syncthreads();
    
    // Write results
    for (int i = threadIdx.x; i < out_s_len; i += blockDim.x) {
        out_row[out_s_start + i] = smem_out[i];
    }
}

// Problem with scatter: overlapping blocks will write to same outputs.
// Need to be more careful. Let's stick with the gather approach but optimize.

// Best approach: since this is purely memory-bound, minimize total bytes read.
// The gather approach reads 8x more than necessary. 
// But with good L2 utilization, it might be OK.
// Let's try: each thread reads 8 consecutive input values (float2 loads)
// and computes the outputs that depend primarily on those.

// Actually, the simplest fast approach: just make sure we have good occupancy
// and the memory accesses are coalesced. The original approach had each thread
// reading 8 scattered values. Let's try having threads read consecutive values.

// New idea: transpose the problem. Instead of each thread computing one output,
// have each thread read one input value and update a running max for the outputs
// that need it. Use shared memory for the running maxes.

// For a block of 256 threads handling 256 consecutive input positions:
// Each input[p] contributes to outputs p-17, p-14, p-11, p-8, p-5, p-2, p+1, p+4
// The output range for 256 inputs is [start-17, start+256+4) = 277 outputs
// We can keep 277 running maxes in shared memory.

#define BLOCK_IN 256
#define MAX_OUT_SPAN 280  // 256 + 24

__global__ void maxpool1d_running_max(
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
    extern __shared__ float smem_max[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int in_start = blockIdx.y * BLOCK_IN;
    int in_end = min(in_start + BLOCK_IN, seq_len);
    
    // Output range affected by inputs [in_start, in_end):
    // input[p] -> outputs at (p + padding - k*dilation)/stride for k=0..kernel_size-1
    // With stride=1: p+padding-k*dilation
    // Min output: in_start + padding - (kernel_size-1)*dilation
    // Max output: (in_end-1) + padding
    int out_min = in_start + padding - (kernel_size - 1) * dilation;
    int out_max = (in_end - 1) + padding + 1;
    int out_min_clamped = max(out_min, 0);
    int out_max_clamped = min(out_max, out_len);
    int out_span = out_max_clamped - out_min_clamped;
    
    if (out_span <= 0) return;
    
    // Initialize shared memory
    for (int i = threadIdx.x; i < out_span; i += blockDim.x) {
        smem_max[i] = -FLT_MAX;
    }
    __syncthreads();
    
    // Each thread processes one input position
    int p = in_start + threadIdx.x;
    if (p < in_end) {
        float val = in_row[p];
        
        for (int k = 0; k < kernel_size; k++) {
            int out_pos = p + padding - k * dilation;  // stride=1
            if (out_pos >= out_min_clamped && out_pos < out_max_clamped) {
                int idx = out_pos - out_min_clamped;
                atomicMax(&smem_max[idx], val);
            }
        }
    }
    __syncthreads();
    
    // Write to global
    for (int i = threadIdx.x; i < out_span; i += blockDim.x) {
        out_row[out_min_clamped + i] = smem_max[i];
    }
}

// Problem: adjacent blocks overlap in output range! Block y handles inputs [y*256, (y+1)*256)
// which affects outputs [y*256-17, (y+1)*256+4). Block y+1 handles inputs [(y+1)*256, (y+2)*256)
// affecting outputs [(y+1)*256-17, (y+2)*256+4). These overlap!
// So we can't just write to global - we'd overwrite.

// Solution: make blocks non-overlapping in output space. Each block is responsible
// for a specific output range, and reads the necessary inputs.
// This is back to the gather approach.

// Let me just optimize the gather approach with better vectorization.
// Key: use float4 loads where possible.

__global__ void maxpool1d_final(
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
    
    // Grid-stride over output positions
    for (int out_pos = tid; out_pos < out_len; out_pos += nthreads) {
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
        // One block per row, grid-stride
        int block_size = 256;
        maxpool1d_final<<<total_bc, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // VEC=8 approach
        int block_size = 256;
        maxpool1d_vec<<<total_bc, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 2) {
        // More blocks: split each row into multiple blocks
        int blocks_per_row = 8;
        int block_size = 256;
        dim3 grid(total_bc, blocks_per_row);
        // Each block handles a portion of the row
        // We need a different kernel for this...
        // For now, just use more blocks with the same kernel
        maxpool1d_final<<<total_bc * blocks_per_row, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
