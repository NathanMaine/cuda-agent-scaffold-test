#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Argmax over dimension 1 for a 3D tensor [batch, dim1, dim2]
// Each block handles one (batch, col) pair, reducing over dim1 rows
// dim1 = 4096, dim2 = 4095, batch = 128

#define BLOCK_SIZE 256
#define ITEMS_PER_THREAD 16  // 4096 / 256 = 16

__global__ void argmax_kernel(
    int* output,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    // Each block handles one (batch_idx, col_idx) pair
    int col = blockIdx.x;
    int batch_idx = blockIdx.y;
    
    if (col >= dim2 || batch_idx >= batch) return;
    
    // Base pointer for this (batch, col) slice
    // Layout: [batch, dim1, dim2] contiguous
    // Element (b, r, c) is at b*dim1*dim2 + r*dim2 + c
    const float* base = input + (size_t)batch_idx * dim1 * dim2 + col;
    
    int tid = threadIdx.x;
    
    // Each thread processes ITEMS_PER_THREAD elements
    // Thread t handles rows: t, t+256, t+512, ...
    float max_val = -INFINITY;
    int max_idx = 0;
    
    for (int i = 0; i < ITEMS_PER_THREAD; i++) {
        int row = tid + i * BLOCK_SIZE;
        float val = base[(size_t)row * dim2];
        if (val > max_val) {
            max_val = val;
            max_idx = row;
        }
    }
    
    // Warp-level reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, max_val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, max_idx, offset);
        if (other_val > max_val) {
            max_val = other_val;
            max_idx = other_idx;
        }
    }
    
    // Shared memory for inter-warp reduction
    __shared__ float warp_max[BLOCK_SIZE / 32];
    __shared__ int warp_idx[BLOCK_SIZE / 32];
    
    int warp_id = tid / 32;
    int lane = tid % 32;
    
    if (lane == 0) {
        warp_max[warp_id] = max_val;
        warp_idx[warp_id] = max_idx;
    }
    
    __syncthreads();
    
    // Final reduction by first warp
    if (warp_id == 0) {
        int num_warps = BLOCK_SIZE / 32;
        float val = (lane < num_warps) ? warp_max[lane] : -INFINITY;
        int idx = (lane < num_warps) ? warp_idx[lane] : 0;
        
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
            int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }
        
        if (lane == 0) {
            output[batch_idx * dim2 + col] = idx;
        }
    }
}

// Optimized version with better memory access pattern
// Process multiple columns per block to improve memory coalescing
#define BLOCK_SIZE2 256
#define COLS_PER_BLOCK 8

__global__ void argmax_kernel_v2(
    int* output,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    // Each block handles COLS_PER_BLOCK consecutive columns for one batch
    int col_start = blockIdx.x * COLS_PER_BLOCK;
    int batch_idx = blockIdx.y;
    
    if (batch_idx >= batch) return;
    
    int tid = threadIdx.x;
    int col_local = tid % COLS_PER_BLOCK;  // 0..7
    int row_group = tid / COLS_PER_BLOCK;  // 0..31
    
    int col = col_start + col_local;
    if (col >= dim2) return;
    
    // Each thread handles rows: row_group, row_group+32, row_group+64, ...
    // Total rows per thread: 4096/32 = 128
    const float* base = input + (size_t)batch_idx * dim1 * dim2 + col;
    
    float max_val = -INFINITY;
    int max_idx = 0;
    
    for (int i = 0; i < dim1 / 32; i++) {
        int row = row_group + i * 32;
        float val = base[(size_t)row * dim2];
        if (val > max_val) {
            max_val = val;
            max_idx = row;
        }
    }
    
    // Warp-level reduction (within each group of 32 threads handling same column)
    // Actually threads with same col_local are in different warps
    // Let me restructure: use shared memory per column
    
    // Better approach: each warp handles one column
    // 256 threads / 32 = 8 warps, each warp handles one column
    // Each thread in warp handles 4096/32 = 128 rows
    
    // Let me redo this properly
}

// Clean version: one block per (batch, col), 256 threads, each thread does 16 rows
__global__ void argmax_kernel_opt(
    int* output,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    int col = blockIdx.x;
    int batch_idx = blockIdx.y;
    
    if (col >= dim2 || batch_idx >= batch) return;
    
    const float* base = input + (size_t)batch_idx * dim1 * dim2 + col;
    int tid = threadIdx.x;
    
    float max_val = -INFINITY;
    int max_idx = 0;
    
    // Grid-stride style: each thread handles 16 consecutive (in stride) elements
    for (int i = 0; i < dim1 / BLOCK_SIZE; i++) {
        int row = tid + i * BLOCK_SIZE;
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
    
    __shared__ float warp_max[8];
    __shared__ int warp_idx[8];
    
    int warp_id = tid >> 5;
    int lane = tid & 31;
    
    if (lane == 0) {
        warp_max[warp_id] = max_val;
        warp_idx[warp_id] = max_idx;
    }
    
    __syncthreads();
    
    if (warp_id == 0) {
        float val = (lane < 8) ? warp_max[lane] : -INFINITY;
        int idx = (lane < 8) ? warp_idx[lane] : 0;
        
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
            int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }
        
        if (lane == 0) {
            output[batch_idx * dim2 + col] = idx;
        }
    }
}

extern "C" void argmax_launcher(
    int* output,
    const float* input,
    int batch,
    int dim1,
    int dim2,
    int config,
    cudaStream_t stream
) {
    dim3 grid(dim2, batch);
    
    if (config == 0) {
        argmax_kernel_opt<<<grid, 256, 0, stream>>>(output, input, batch, dim1, dim2);
    } else {
        argmax_kernel<<<grid, 256, 0, stream>>>(output, input, batch, dim1, dim2);
    }
}
