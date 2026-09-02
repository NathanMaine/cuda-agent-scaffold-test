#include <cuda_runtime.h>

__global__ void axpby_kernel(float* __restrict__ output,
                            const float* __restrict__ a,
                            const float* __restrict__ b,
                            float alpha,
                            int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = alpha * a[idx] + b[idx];
    }
}

extern "C" void axpby_launcher(
    float* output,
    const float* a,
    const float* b,
    float alpha,
    int n,
    cudaStream_t stream
) {
    int block = 256;
    int grid = (n + block - 1) / block;
    axpby_kernel<<<grid, block, 0, stream>>>(output, a, b, alpha, n);
}
