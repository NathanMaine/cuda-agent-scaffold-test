#include <cuda_runtime.h>

// Reverse cumsum along dim=1 for a 2D tensor (rows x cols)
// For each row, compute: out[i] = sum of input[i..cols-1]
// This is equivalent to: total_sum - prefix_sum[i-1] where prefix_sum is standard cumsum

// Block-level parallel scan (Blelloch) for one row
// Each block handles one row of COLS elements

#define COLS 32768
#define BLOCK_SIZE 1024

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int cols = COLS;
    
    // Shared memory for the scan
    __shared__ float sdata[BLOCK_SIZE];
    
    // Each thread loads multiple elements (grid-stride within the block)
    int stride = BLOCK_SIZE;
    
    // Load data into shared memory (each thread loads cols/BLOCK_SIZE elements)
    int elems_per_thread = cols / BLOCK_SIZE; // 32768/1024 = 32
    
    // We'll do a parallel scan on the reversed row
    // First, load the row in reverse order into shared memory
    // Actually, let's think differently:
    // out[i] = sum(input[i], input[i+1], ..., input[cols-1])
    // = total - sum(input[0], input[1], ..., input[i-1])
    // So we need: total = sum of all elements, and prefix_sum[i] = sum(input[0..i])
    // Then out[i] = total - prefix_sum[i] + input[i] = total - prefix_sum[i-1] (with prefix_sum[-1]=0)
    
    // Simpler: just do a standard inclusive prefix sum, then out[i] = total - prefix[i-1]
    // where prefix[i] = sum(input[0..i])
    
    // Let's use a different approach: each thread computes partial sums, then we do a block scan
    
    // Load elements into shared memory in reverse order for the scan
    // Actually, let's just do: compute total sum, then compute prefix sum, then out[i] = total - prefix[i] + input[i]
    
    // Phase 1: Load and compute partial sums
    float local_sum = 0.0f;
    for (int i = tid; i < cols; i += stride) {
        local_sum += input[row * cols + i];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Phase 2: Block-level scan of partial sums
    for (int s = 1; s < BLOCK_SIZE; s <<= 1) {
        float val = (tid >= s) ? sdata[tid - s] : 0.0f;
        __syncthreads();
        if (tid >= s) {
            sdata[tid] += val;
        }
        __syncthreads();
    }
    
    // sdata[BLOCK_SIZE-1] now contains the total sum
    float total = sdata[BLOCK_SIZE - 1];
    
    // Phase 3: Compute prefix sums and write output
    // We need prefix[i] = sum(input[0..i]) for each i
    // Then out[i] = total - prefix[i] + input[i] = total - (prefix[i] - input[i]) = total - sum(input[0..i-1])
    
    // Let's recompute: we need the inclusive prefix sum of the original row
    // Then out[i] = total - prefix[i] + input[i]
    
    // Actually simpler: out[i] = total - sum(input[0..i-1])
    // sum(input[0..i-1]) = prefix[i-1] (exclusive prefix sum at position i)
    
    // Let me redo: compute exclusive prefix sum, then out[i] = total - excl_prefix[i]
    
    // But we already used shared memory. Let me reload and do a proper scan.
    
    // Alternative simpler approach: 
    // 1. Compute total sum (done above)
    // 2. For each element, compute the sum of all elements before it (exclusive prefix)
    // 3. out[i] = total - excl_prefix[i]
    
    // Let's do a proper Blelloch scan for the exclusive prefix sum
    
    // Reload into shared memory
    for (int i = tid; i < cols; i += stride) {
        sdata[i % BLOCK_SIZE] = input[row * cols + i];
    }
    __syncthreads();
    
    // This approach is getting complex. Let me use a simpler method:
    // Since cols = 32768 and BLOCK_SIZE = 1024, each thread handles 32 elements.
    // 
    // Better approach: Use a warp-level scan + block-level scan
    // Or even simpler: since we just need total - prefix_before[i],
    // and we can compute this with a single pass if we process from right to left.
    
    // Let me restart with a cleaner approach:
    // Process each row with a block. Each thread in the block handles a subset of elements.
    // We do a parallel scan to get the prefix sums, then compute the output.
    
    // Actually, the cleanest approach for reverse cumsum:
    // out[i] = sum(input[i..N-1])
    // We can compute this by: total_sum - sum(input[0..i-1])
    // 
    // Step 1: Compute total_sum (block reduction)
    // Step 2: Compute exclusive prefix sum (parallel scan)
    // Step 3: out[i] = total_sum - excl_prefix[i]
    
    // Let me implement this properly.
    
    // Step 1: Compute total sum
    float sum = 0.0f;
    for (int i = tid; i < cols; i += stride) {
        sum += input[row * cols + i];
    }
    sdata[tid] = sum;
    __syncthreads();
    
    // Block reduction for total
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    float total_sum = sdata[0];
    __syncthreads();
    
    // Step 2: Compute exclusive prefix sum using Blelloch scan
    // Load elements into shared memory (one per thread, but we have 32768 elements and 1024 threads)
    // Each thread handles 32 elements. We'll do a multi-level scan.
    
    // For simplicity and correctness, let's use a different strategy:
    // Each thread computes the sum of its assigned elements, then we do a block scan
    // on those partial sums, then each thread adds the block prefix to its elements.
    
    // Thread t handles elements: t, t+1024, t+2048, ..., t+31744 (32 elements)
    // We need the exclusive prefix sum for each element.
    
    // Let's compute partial sums per thread, then scan those, then each thread
    // computes the prefix within its own elements.
    
    // This is getting complex. Let me use a simpler but still efficient approach:
    // Use 32768 threads per row (one thread per element) with a grid of 32768 blocks.
    // But that's too many blocks. 
    
    // Alternative: Use a 1D grid where each block handles multiple rows.
    // 
    // Actually, for 32768x32768, let's use a different strategy:
    // Launch one block per row, with 1024 threads. Each thread handles 32 elements.
    // We do a two-level scan: within-thread (sequential) and across-thread (parallel).
    
    // Let me just implement it step by step:
    
    // Reload input into shared memory for the scan
    // Since we have 32768 elements and 1024 threads, each thread loads 32 elements.
    // We'll store them in a 2D shared memory array or just process sequentially.
    
    // For the exclusive prefix sum:
    // 1. Each thread computes the sum of its 32 elements (partial sum)
    // 2. Do a block scan on the 1024 partial sums
    // 3. Each thread adds the block prefix to its elements and computes local prefix
    
    // Let's implement this:
    
    // Step 2a: Each thread computes partial sum of its elements
    float partial_sum = 0.0f;
    for (int i = tid; i < cols; i += stride) {
        partial_sum += input[row * cols + i];
    }
    sdata[tid] = partial_sum;
    __syncthreads();
    
    // Step 2b: Block scan (Blelloch) on partial sums
    // Up-sweep
    for (int s = 1; s < BLOCK_SIZE; s <<= 1) {
        float val = (tid >= s) ? sdata[tid - s] : 0.0f;
        __syncthreads();
        if (tid >= s) {
            sdata[tid] += val;
        }
        __syncthreads();
    }
    
    // Now sdata[tid] contains the inclusive prefix sum of partial sums up to tid
    // We need exclusive prefix, so: excl_prefix[tid] = sdata[tid] - partial_sum
    // But we overwrote partial_sum. Let's save it.
    
    // Actually, let me redo this more carefully.
    
    // I'll use a different, cleaner implementation.
    
    // For now, let me just use a simple approach that's correct:
    // Each thread handles one element, and we use a grid-stride loop over all elements.
    // But that won't work for cumsum since it's sequential.
    
    // OK, let me just implement a correct block-per-row scan.
    
    // I'll restart the kernel with a clean implementation.
}

// Clean implementation
__global__ void reverse_cumsum_v2(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = blockDim.x; // 1024
    
    __shared__ float sdata[1024];
    
    // Each thread handles cols/nthreads = 32 elements
    int elems_per_thread = cols / nthreads;
    
    // Step 1: Each thread computes the sum of its assigned elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Block-level exclusive prefix sum (Blelloch scan)
    // Up-sweep (reduce)
    for (int s = 1; s < nthreads; s <<= 1) {
        float val = (tid >= s) ? sdata[tid - s] : 0.0f;
        __syncthreads();
        if (tid >= s) {
            sdata[tid] += val;
        }
        __syncthreads();
    }
    
    // sdata[nthreads-1] = total sum
    float total = sdata[nthreads - 1];
    
    // Down-sweep (scan)
    sdata[nthreads - 1] = 0.0f;
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            float val = sdata[tid + s];
            sdata[tid + s] += sdata[tid];
            sdata[tid] = val;
        }
        __syncthreads();
    }
    
    // Now sdata[tid] = exclusive prefix sum of partial sums before thread tid
    float block_prefix = sdata[tid];
    
    // Step 3: Each thread computes the output for its elements
    // For element at position idx = tid + i*nthreads:
    // out[idx] = total - (block_prefix + sum of elements in this thread's group before i)
    
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[row * cols + idx];
        // The sum of all elements before idx = block_prefix + running_sum
        output[row * cols + idx] = total - block_prefix - running_sum;
        running_sum += val;
    }
}

extern "C" void reverse_cumsum_launcher(
    const float* input,
    float* output,
    int rows,
    int cols,
    int config,
    cudaStream_t stream
) {
    dim3 grid(rows);
    dim3 block(1024);
    
    reverse_cumsum_v2<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
