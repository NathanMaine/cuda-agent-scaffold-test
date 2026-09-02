#include <cuda_runtime.h>

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    
    if (threadIdx.x == 0) {
        const float* row_ptr = input + (size_t)row * cols;
        float* out_ptr = output + (size_t)row * cols;
        
        float running_sum = 0.0f;
        for (int c = cols - 1; c >= 0; c--) {
            running_sum += row_ptr[c];
            out_ptr[c] = running_sum;
        }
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
    dim3 block(1);
    
    reverse_cumsum_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
