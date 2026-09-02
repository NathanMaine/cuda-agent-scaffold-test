#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

// Reverse cumulative sum: out[i] = sum(input[i..cols-1])
// Strategy: one block per row, 1024 threads, each handles 32 elements
// Use proper Blelloch scan for the 1024 partial sums

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = BLOCK_SIZE;
    int elems_per_thread = cols / nthreads; // 32
    
    __shared__ float sdata[BLOCK_SIZE];
    
    // Step 1: Each thread computes partial sum of its 32 elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Blelloch exclusive scan on sdata[0..1023]
    // Up-sweep
    for (int s = 1; s < nthreads; s <<= 1) {
        float val = (tid >= s) ? sdata[tid - s] : 0.0f;
        __syncthreads();
        if (tid >= s) {
            sdata[tid] += val;
        }
        __syncthreads();
    }
    
    // sdata[nthreads-1] = total sum of all partial sums
    float total = sdata[nthreads - 1];
    
    // Down-sweep
    sdata[nthreads - 1] = 0.0f;
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (tid < s) {
            float temp = sdata[tid + s];
            sdata[tid + s] += sdata[tid];
            sdata[tid] = temp;
        }
        __syncthreads();
    }
    
    // Now sdata[tid] = exclusive prefix sum = sum of original sdata[0..tid-1]
    float block_prefix = sdata[tid];
    
    // Step 3: Compute output for each element
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[row * cols + idx];
        // sum of all elements before idx = block_prefix + running_sum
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
