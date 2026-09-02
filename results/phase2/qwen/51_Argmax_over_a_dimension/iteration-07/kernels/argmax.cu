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

// Optimized: 512 threads per block, each handles 8 rows (4096/512=8)
// Process 2 columns per block for better MLP
#define BLOCK_SIZE 512
#define COLS_PER_BLOCK 2

__global__ void argmax_opt_kernel(
    unsigned long long* results,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    int col_start = blockIdx.x * COLS_PER_BLOCK;
    int batch_idx = blockIdx.y;
    
    if (batch_idx >= batch) return;
    
    int tid = threadIdx.x;
    int col_local = tid % COLS_PER_BLOCK;
    int col = col_start + col_local;
    
    if (col >= dim2) return;
    
    const float* base = input + (size_t)batch_idx * dim1 * dim2 + col;
    
    float max_val = -INFINITY;
    int max_idx = 0;
    
    // 4096 / 512 = 8 iterations
    #pragma unroll 8
    for (int i = 0; i < 8; i++) {
        int row = tid / COLS_PER_BLOCK + i * (BLOCK_SIZE / COLS_PER_BLOCK);
        float val = base[(size_t)row * dim2];
        if (val > max_val) {
            max_val = val;
            max_idx = row;
        }
    }
    
    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, max_val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, max_idx, offset);
        if (other_val > max_val) {
            max_val = other_val;
            max_idx = other_idx;
        }
    }
    
    __shared__ float warp_max[16];
    __shared__ int warp_idx[16];
    
    int warp_id = tid >> 5;
    int lane = tid & 31;
    
    if (lane == 0) {
        warp_max[warp_id] = max_val;
        warp_idx[warp_id] = max_idx;
    }
    
    __syncthreads();
    
    if (warp_id == 0) {
        float val = (lane < 16) ? warp_max[lane] : -INFINITY;
        int idx = (lane < 16) ? warp_idx[lane] : 0;
        
        for (int offset = 8; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
            int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }
        
        if (lane == 0) {
            int sortable = float_to_sortable(val);
            int neg_row = INT_MAX - idx;
            unsigned long long packed = ((unsigned long long)(unsigned int)sortable << 32) | (unsigned int)neg_row;
            size_t out_idx = (size_t)batch_idx * dim2 + col;
            atomicMax(&results[out_idx], packed);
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
    
    int num_col_blocks = (dim2 + COLS_PER_BLOCK - 1) / COLS_PER_BLOCK;
    dim3 grid(num_col_blocks, batch);
    argmax_opt_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        results, input, batch, dim1, dim2);
    
    int blocks = (total + 255) / 256;
    finalize_kernel<<<blocks, 256, 0, stream>>>(output, results, total);
    
    cudaFree(results);
}
