#include <cuda_runtime.h>
#include <float.h>

// Key insight: to minimize global memory reads, each thread should read a contiguous
// chunk of input and compute ALL outputs that depend on those inputs.
// 
// For input positions [p, p+CHUNK), the outputs that depend on them are:
// output[o] depends on input[o-4], input[o-1], input[o+2], input[o+5], input[o+8], input[o+11], input[o+14], input[o+17]
// So input[p] is used by outputs: p+4, p+1, p-2, p-5, p-8, p-11, p-14, p-17
// Input[p+CHUNK-1] is used by outputs: p+CHUNK-1+4, p+CHUNK-1+1, ..., p+CHUNK-1-17
// 
// Total output range: [p-17, p+CHUNK+3] = CHUNK+21 outputs
// 
// If CHUNK=32: each thread reads 32 inputs, computes 53 outputs
// Read:write ratio = 32:53, but we need to write each output exactly once.
// The problem: adjacent threads' output ranges overlap!
// Thread handling [p, p+32) writes outputs [p-17, p+35)
// Thread handling [p+32, p+64) writes outputs [p+15, p+67)
// Overlap: [p+15, p+35) = 21 outputs written by both threads!
//
// Solution: use a non-overlapping assignment. Each thread is responsible for a specific
// output range, and reads the necessary inputs. This is the gather approach.
//
// Alternative: use shared memory to resolve conflicts. A block of threads cooperatively
// processes a tile, with shared memory for the output accumulation.

// Let me try a different approach: since the problem is memory-bound and we're at 36ms
// while the theoretical minimum is ~23ms, the issue might be that we're not achieving
// peak memory bandwidth. Let me try a simpler kernel with better memory access patterns.

// The key: make sure consecutive threads access consecutive memory locations.
// In the gather approach, thread i reads input[i-4], input[i-1], input[i+2], etc.
// These are NOT consecutive - thread 0 reads positions -4,-1,2,5,8,11,14,17
// Thread 1 reads positions -3,0,3,6,9,12,15,18
// The accesses are strided by 1, so they ARE coalesced! Each warp of 32 threads
// reads 32 consecutive positions for each of the 8 kernel positions.
// So the memory access IS coalesced. The issue must be elsewhere.

// Let me check: total data moved = 8 * 3.2GB reads + 3.2GB writes = 28.8GB
// At 273 GB/s: 105ms. But we get 36ms, so effective bandwidth is ~800 GB/s.
// That suggests L2 cache is helping a lot (3.2GB input fits in L2? No, GB10 has 128MB L2).
// Actually with 12288 rows of 65536 floats = 256KB per row, and 128MB L2,
// we can cache ~512 rows at a time. So there IS significant L2 reuse.

// The torch.compile version at 26ms moves the same 28.8GB, achieving ~1.1 TB/s effective.
// We need to match that. Let me try to maximize L2 hit rate by processing data in a
// way that keeps hot data in L2.

// Actually, let me just try a very simple, clean kernel and see if the issue is
// something else (like launch overhead, or the 2D grid being inefficient).

__global__ void maxpool1d_simple(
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

// Try with 1024 threads
__global__ void maxpool1d_simple_1024(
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

// Process 2 outputs per thread to reduce index computation overhead
__global__ void maxpool1d_two(
    const float* __restrict__ input,
    float* __restrict__ output,
    int total_pairs,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= total_pairs) return;
    
    int out_pos0 = idx * 2;
    int out_pos1 = out_pos0 + 1;
    int row = out_pos0 / out_len;
    
    const float* in_row = input + (size_t)row * seq_len;
    
    // Output 0
    int base0 = out_pos0 * stride - padding;
    float max0 = -FLT_MAX;
    #pragma unroll
    for (int k = 0; k < kernel_size; k++) {
        int in_pos = base0 + k * dilation;
        if (in_pos >= 0 && in_pos < seq_len) {
            float val = in_row[in_pos];
            max0 = fmaxf(max0, val);
        }
    }
    output[idx * 2] = max0;
    
    // Output 1
    if (out_pos1 < out_len) {
        int base1 = out_pos1 * stride - padding;
        float max1 = -FLT_MAX;
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base1 + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                float val = in_row[in_pos];
                max1 = fmaxf(max1, val);
            }
        }
        output[idx * 2 + 1] = max1;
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
        // Simple flat kernel, 256 threads
        int block_size = 256;
        int grid_size = (total + block_size - 1) / block_size;
        maxpool1d_simple<<<grid_size, block_size, 0, stream>>>(
            input, output, total, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // 1024 threads
        int block_size = 1024;
        int grid_size = (total + block_size - 1) / block_size;
        maxpool1d_simple_1024<<<grid_size, block_size, 0, stream>>>(
            input, output, total, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 2) {
        // Two outputs per thread
        int total_pairs = (total + 1) / 2;
        int block_size = 256;
        int grid_size = (total_pairs + block_size - 1) / block_size;
        maxpool1d_two<<<grid_size, block_size, 0, stream>>>(
            input, output, total_pairs, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else {
        // 512 threads
        int block_size = 512;
        int grid_size = (total + block_size - 1) / block_size;
        maxpool1d_simple<<<grid_size, block_size, 0, stream>>>(
            input, output, total, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
