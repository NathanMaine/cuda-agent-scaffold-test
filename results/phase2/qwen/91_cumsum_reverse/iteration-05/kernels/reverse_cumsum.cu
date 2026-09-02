#include <cuda_runtime.h>

#define BLOCK_SIZE 1024

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = BLOCK_SIZE;
    int elems_per_thread = cols / nthreads; // 32
    
    __shared__ float sdata[BLOCK_SIZE];
    __shared__ float s_prefix[BLOCK_SIZE];
    __shared__ float s_total;
    
    // Step 1: Each thread computes partial sum of its 32 elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Thread 0 computes exclusive prefix sums and total
    if (tid == 0) {
        float running = 0.0f;
        for (int i = 0; i < nthreads; i++) {
            s_prefix[i] = running;
            running += sdata[i];
        }
        s_total = running;
    }
    __syncthreads();
    
    // Step 3: Each thread computes output for its 32 elements
    float block_prefix = s_prefix[tid];
    float total = s_total;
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
