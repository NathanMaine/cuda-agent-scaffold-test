#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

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
    
    // Step 2: Each thread computes the sum of all partial sums before it
    // and the total sum, by directly summing sdata
    float prefix = 0.0f;
    float total = 0.0f;
    for (int i = 0; i < nthreads; i++) {
        if (i < tid) {
            prefix += sdata[i];
        }
        total += sdata[i];
    }
    
    // Step 3: Each thread computes output for its 32 elements
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[row * cols + idx];
        output[row * cols + idx] = total - prefix - running_sum;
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
