#include <cuda_runtime.h>

// Reverse cumulative sum along dim=1 for a 2D tensor
// out[i] = sum(input[i], input[i+1], ..., input[cols-1])
// = total_sum - sum(input[0], input[1], ..., input[i-1])
// = total_sum - exclusive_prefix_sum[i]

#define BLOCK_SIZE 1024

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = BLOCK_SIZE;
    
    __shared__ float sdata[BLOCK_SIZE];
    
    int elems_per_thread = cols / nthreads; // 32768/1024 = 32
    
    // Step 1: Each thread computes partial sum of its assigned elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Blelloch scan to compute exclusive prefix sums of partial sums
    // Up-sweep (reduce phase)
    for (int s = 1; s < nthreads; s <<= 1) {
        float val = (tid >= s) ? sdata[tid - s] : 0.0f;
        __syncthreads();
        if (tid >= s) {
            sdata[tid] += val;
        }
        __syncthreads();
    }
    
    // sdata[nthreads-1] now contains the total sum
    float total = sdata[nthreads - 1];
    
    // Down-sweep (scan phase) - compute exclusive prefix sums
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
    
    // Step 3: Each thread computes output for its elements
    // For element at position idx = tid + i*nthreads:
    // exclusive_prefix[idx] = block_prefix + (sum of elements in this thread's group before position i)
    // out[idx] = total - exclusive_prefix[idx]
    
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[row * cols + idx];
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
    dim3 block(BLOCK_SIZE);
    
    reverse_cumsum_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
