#include <cuda_runtime.h>

__global__ void axpby_kernel(float* __restrict__ out,
                             const float* __restrict__ a,
                             const float* __restrict__ b,
                             float alpha,
                             int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride) {
        out[i] = alpha * a[i] + b[i];
    }
}

extern "C" void axpby_launcher(float* out,
                               const float* a,
                               const float* b,
                               float alpha,
                               int n,
                               cudaStream_t stream) {
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    axpby_kernel<<<blocks, threads, 0, stream>>>(out, a, b, alpha, n);
}
