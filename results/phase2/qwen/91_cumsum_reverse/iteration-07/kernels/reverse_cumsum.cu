#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = BLOCK_SIZE;
    int elems_per_thread = cols / nthreads; // 32768/256 = 128
    
    __shared__ float sdata[BLOCK_SIZE];
    
    // Step 1: Each thread computes partial sum of its elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[(size_t)row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Each thread computes prefix (sum of sdata[0..tid-1]) and total
    float prefix = 0.0f;
    float total = 0.0f;
    for (int i = 0; i < nthreads; i++) {
        total += sdata[i];
        if (i == tid) break;
        prefix += sdata[i];
    }
    // Fix: the above loop breaks at i==tid, so prefix = sum(sdata[0..tid-1]) and total is incomplete
    // Let me redo this properly
    prefix = 0.0f;
    total = 0.0f;
    for (int i = 0; i < nthreads; i++) {
        total += sdata[i];
    }
    for (int i = 0; i < tid; i++) {
        prefix += sdata[i];
    }
    
    // Step 3: Each thread computes output for its elements
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[(size_t)row * cols + idx];
        output[(size_t)row * cols + idx] = total - prefix - running_sum;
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
