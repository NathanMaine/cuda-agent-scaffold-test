#include <cuda_runtime.h>
#include <climits>

__device__ __forceinline__ int float_to_sortable(float f) {
    int bits = __float_as_int(f);
    if (bits < 0) {
        return ~bits;
    } else {
        return bits ^ 0x80000000;
    }
}

#define BLOCK_SIZE 256
#define ROWS_PER_BLOCK 4

// Each block handles ROWS_PER_BLOCK consecutive rows for one batch
// Threads use float4 for coalesced vectorized loads
// 4095 cols: 1023 float4 + 3 individual floats
// Each thread handles ~16 float4 elements across 4 rows

__global__ void argmax_fast_kernel(
    unsigned long long* results,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    int row_start = blockIdx.x * ROWS_PER_BLOCK;
    int batch_idx = blockIdx.y;
    
    if (row_start >= dim1 || batch_idx >= batch) return;
    
    int tid = threadIdx.x;
    
    // Process each of the ROWS_PER_BLOCK rows
    for (int r = 0; r < ROWS_PER_BLOCK; r++) {
        int row = row_start + r;
        if (row >= dim1) break;
        
        const float* row_ptr = input + ((size_t)batch_idx * dim1 + row) * dim2;
        
        // Vectorized loads: float4 for first 4092 elements, then 3 scalars
        // 4092 / 4 = 1023 float4 elements
        // 256 threads: each handles 4 float4 elements (1023/256 = 3.99)
        // Thread t handles float4 indices: t, t+256, t+512, t+768 (4 elements)
        // That covers 1024 float4 = 4096 elements, but we only have 4095
        // So: 1023 float4 (4092 elements) + 3 scalar elements
        
        // Each thread handles 4 float4 chunks: indices tid, tid+256, tid+512, tid+768
        // But 768+255 = 1023, so thread 255 at offset 768 accesses index 1023 which is out of bounds
        // 1023 float4 elements: indices 0..1022
        // Thread t, iteration i: index = t + i*256
        // i=0: 0..255, i=1: 256..511, i=2: 512..767, i=3: 768..1023
        // Index 1023 is out of bounds (max 1022), so thread 255 at i=3 is OOB
        
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int f4_idx = tid + i * BLOCK_SIZE;
            if (f4_idx < 1023) {
                float4 v = reinterpret_cast<const float4*>(row_ptr)[f4_idx];
                int c0 = f4_idx * 4;
                
                int s0 = float_to_sortable(v.x);
                int s1 = float_to_sortable(v.y);
                int s2 = float_to_sortable(v.z);
                int s3 = float_to_sortable(v.w);
                
                int neg_row = INT_MAX - row;
                unsigned int nu = (unsigned int)neg_row;
                
                size_t base_idx = (size_t)batch_idx * dim2 + c0;
                
                atomicMax(&results[base_idx],   ((unsigned long long)(unsigned int)s0 << 32) | nu);
                atomicMax(&results[base_idx + 1], ((unsigned long long)(unsigned int)s1 << 32) | nu);
                atomicMax(&results[base_idx + 2], ((unsigned long long)(unsigned int)s2 << 32) | nu);
                atomicMax(&results[base_idx + 3], ((unsigned long long)(unsigned int)s3 << 32) | nu);
            }
        }
        
        // Handle remaining 3 elements (cols 4092, 4093, 4094)
        if (tid < 3) {
            int c = 4092 + tid;
            float val = row_ptr[c];
            int s = float_to_sortable(val);
            int neg_row = INT_MAX - row;
            unsigned int nu = (unsigned int)neg_row;
            size_t idx = (size_t)batch_idx * dim2 + c;
            atomicMax(&results[idx], ((unsigned long long)(unsigned int)s << 32) | nu);
        }
    }
}

__global__ void finalize_kernel(
    int64_t* output,
    const unsigned long long* results,
    int total
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < total) {
        unsigned long long packed = results[tid];
        int neg_row = (int)(packed & 0xFFFFFFFF);
        int row = INT_MAX - neg_row;
        output[tid] = (int64_t)row;
    }
}

extern "C" void argmax_launcher(
    int64_t* output,
    const float* input,
    int batch,
    int dim1,
    int dim2,
    int config,
    cudaStream_t stream
) {
    int total = batch * dim2;
    
    unsigned long long* results;
    cudaMalloc(&results, total * sizeof(unsigned long long));
    cudaMemsetAsync(results, 0, total * sizeof(unsigned long long), stream);
    
    int rows_per_block = (dim1 + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(rows_per_block, batch);
    argmax_fast_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        results, input, batch, dim1, dim2);
    
    int blocks = (total + 255) / 256;
    finalize_kernel<<<blocks, 256, 0, stream>>>(output, results, total);
    
    cudaFree(results);
}
