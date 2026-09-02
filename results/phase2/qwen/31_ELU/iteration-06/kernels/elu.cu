#include <cuda_runtime.h>

__global__ void elu_kernel(float* __restrict__ output, const float* __restrict__ input, int n, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n; i += stride) {
        float v = input[i];
        output[i] = (v > 0.0f) ? v : alpha * (expf(v) - 1.0f);
    }
}

extern "C" void elu_launcher(
    float* output,
    const float* input,
    int n,
    float alpha,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    
    elu_kernel<<<blocks, threads, 0, stream>>>(
        output, input, n, alpha);
}
