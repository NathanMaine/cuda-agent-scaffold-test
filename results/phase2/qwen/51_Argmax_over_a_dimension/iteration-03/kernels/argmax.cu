#include <cuda_runtime.h>

// Strategy: Each block handles one batch row and a chunk of columns.
// For coalesced access, threads in a warp should access consecutive memory.
// Input layout: [batch, dim1, dim2] where dim2=4095 (odd!)
// Element (b, r, c) is at b*dim1*dim2 + r*dim2 + c
// 
// For a fixed (b, r), consecutive c values are consecutive in memory.
// So if we fix b and r, and have threads handle consecutive c, we get coalescing.
// 
// New approach: Each block handles one (batch, row_chunk) where row_chunk covers
// multiple rows. Each thread accumulates max over its assigned rows for a given column.
// But this doesn't give coalescing either since we stride by dim2.
//
// Best approach for this problem: 
// - 524160 output elements (128 * 4095)
// - Each output element requires reading 4096 floats
// - Total reads: 524160 * 4096 * 4 bytes = 8.59 GB
// - This is purely memory bound
//
// For coalescing: if we process one row at a time, all threads in a block can read
// consecutive columns. So: block handles one (batch, row), threads read consecutive cols.
// Then we need to reduce across rows using atomics or shared memory.
//
// Plan: 
// - Grid: (dim2/threads_per_row, dim1, batch) - too many blocks
// - Better: Each block handles one (batch, col_group) where col_group = 32 cols
//   Threads in warp read consecutive cols for one row, then reduce across rows

// Actually simplest high-perf approach:
// Each block = 256 threads handles 256 consecutive columns for one batch
// Each thread is responsible for one column, reads all 4096 rows for that column
// Access pattern: thread t reads input[batch*dim1*dim2 + row*dim2 + col_start + t]
// Consecutive threads read addresses dim2=4095 apart - NOT coalesced!

// For coalescing, we need consecutive threads to read consecutive addresses.
// So: fix a row, have threads read consecutive columns.
// 
// Revised plan:
// - Each block handles one (batch_idx, row) pair
// - 256 threads each handle a chunk of columns (4095/256 ~ 16 cols per thread)
// - Each thread computes local max for its columns
// - But we need argmax per column, not per row...
//
// The fundamental issue: argmax over dim1 means for each (b,c) we scan all rows.
// The memory access for one (b,c) is strided by dim2.
//
// Best coalescing strategy: Process one row at a time across all columns.
// For row r, all (b,c) pairs need input[b, r, c].
// If we have a block handle one (b, r), threads read consecutive c -> coalesced!
// Then we need to combine results across all r for each c.
//
// Use atomicMax on a float array? No, we need argmax (index of max).
// 
// Alternative: Two-kernel approach or use shared memory with multiple rows per block.
//
// Let's try: Block handles (batch_idx, row_chunk) where row_chunk = 16 rows
// 256 threads, each handles 16 columns (4095/256 doesn't divide evenly)
// Actually 4095 = 256*15 + 255, so 255 threads handle 16 cols, 1 thread handles 15
//
// Simpler: Just use the strided access but with more threads to hide latency.
// The key insight: 8.59GB of data must be read. At ~2TB/s bandwidth, that's ~4.3ms.
// Torch does it in 43ms, so there's lots of room.

// Let me try a different approach: each warp handles one column
// 32 threads in a warp each handle 4096/32 = 128 rows for one column
// Thread t in warp reads rows: t, t+32, t+64, ... for column c
// Address: base + (t + i*32) * dim2
// Consecutive threads (t, t+1) read addresses dim2 apart - still not coalesced

// The ONLY way to get coalesced access is to have consecutive threads read consecutive addresses.
// That means for a fixed row, consecutive threads read consecutive columns.
//
// Final approach: 
// Block handles one (batch, row) pair. 256 threads cover 4095 columns.
// Each thread handles ~16 columns. For each column, it reads the value at this row.
// We use atomic operations to update the global max and argmax.
// But atomicMax doesn't work for argmax (need to track index).
//
// Use a custom atomic: atomicCAS loop on (value, index) pair.
// Or: use shared memory to reduce within block, then one atomic per column per block.
//
// Actually, let's just go with the simple strided approach but optimize it:
// The 43ms torch time suggests it's not well optimized either.
// Let me try with 512 threads and see if that helps.

#define BLOCK_SIZE 256

__global__ void argmax_kernel_v3(
    int64_t* output,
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
    
    // Each thread handles dim1/BLOCK_SIZE = 16 rows
    // Use unrolled loop for better ILP
    #pragma unroll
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
            output[batch_idx * dim2 + col] = (int64_t)idx;
        }
    }
}

// Coalesced approach: each block handles one (batch, row), threads read consecutive cols
// Use atomicCAS to update global (max_val, max_idx) for each column
struct MaxIdx {
    float val;
    int idx;
};

__global__ void argmax_kernel_coalesced(
    int64_t* output,
    const float* input,
    float* max_vals,  // temporary: [batch, dim2] max values
    int* max_idxs,    // temporary: [batch, dim2] max indices
    int batch,
    int dim1,
    int dim2
) {
    int row = blockIdx.x;
    int batch_idx = blockIdx.y;
    
    if (row >= dim1 || batch_idx >= batch) return;
    
    int tid = threadIdx.x;
    
    // Each thread handles multiple columns
    // 4095 columns / 256 threads = 15.99... so 16 cols per thread (last thread does 15)
    const float* row_ptr = input + ((size_t)batch_idx * dim1 + row) * dim2;
    
    for (int c = tid; c < dim2; c += BLOCK_SIZE) {
        float val = row_ptr[c];
        
        // Atomic update: if val > current max, update
        size_t out_idx = (size_t)batch_idx * dim2 + c;
        
        // Use atomicCAS for (val, idx) pair
        // Pack into 64-bit: upper 32 = float bits, lower 32 = index
        // Actually, let's use a simpler approach with two atomics
        
        // Compare and swap on max_vals
        float* mv = &max_vals[out_idx];
        int* mi = &max_idxs[out_idx];
        
        float old_val = *mv;
        while (val > old_val) {
            int old_idx = *mi;
            // CAS on val
            float new_val = atomicCAS((int*)mv, __float_as_int(old_val), __float_as_int(val));
            if (new_val == old_val) {
                // We won the CAS, update index
                *mi = row;
                break;
            }
            old_val = new_val;
        }
    }
}

// Final reduction kernel: convert max_idxs to output
__global__ void finalize_kernel(
    int64_t* output,
    const int* max_idxs,
    int total
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < total) {
        output[tid] = (int64_t)max_idxs[tid];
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
    if (config == 0) {
        // Simple strided approach
        dim3 grid(dim2, batch);
        argmax_kernel_v3<<<grid, 256, 0, stream>>>(output, input, batch, dim1, dim2);
    } else {
        // Coalesced approach with atomics
        int total = batch * dim2;
        
        // Allocate temp buffers
        float* max_vals;
        int* max_idxs;
        cudaMalloc(&max_vals, total * sizeof(float));
        cudaMalloc(&max_idxs, total * sizeof(int));
        
        // Initialize to -inf and 0
        cudaMemsetAsync(max_vals, 0xFF, total * sizeof(float), stream);  // -inf in float
        cudaMemsetAsync(max_idxs, 0, total * sizeof(int), stream);
        
        // Main kernel: coalesced reads
        dim3 grid2(dim1, batch);
        argmax_kernel_coalesced<<<grid2, 256, 0, stream>>>(
            output, input, max_vals, max_idxs, batch, dim1, dim2);
        
        // Finalize
        int blocks = (total + 255) / 256;
        finalize_kernel<<<blocks, 256, 0, stream>>>(output, max_idxs, total);
        
        cudaFree(max_vals);
        cudaFree(max_idxs);
    }
}
