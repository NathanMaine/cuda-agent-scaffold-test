#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* output, const float4* input, int n4, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n4; i += stride) {
        float4 v = input[i];
        float4 r;
        r.x = (v.x > 0.0f) ? v.x : alpha * (expf(v.x) - 1.0f);
        r.y = (v.y > 0.0f) ? v.y : alpha * (expf(v.y) - 1.0f);
        r.z = (v.z > 0.0f) ? v.z : alpha * (expf(v.z) - 1.0f);
        r.w = (v.w > 0.0f) ? v.w : alpha * (expf(v.w) - 1.0f);
        output[i] = r;
    }
}

__global__ void elu_kernel_scalar(float* output, const float* input, int n, float alpha) {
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
    int n4 = n / 4;
    int remainder = n % 4;

    if (n4 > 0) {
        int threads = 256;
        int blocks = (n4 + threads - 1) / threads;
        // Cap blocks to avoid excessive grid
        if (blocks > 65535) blocks = 65535;
        elu_kernel_vec4<<<blocks, threads, 0, stream>>>(
            (float4*)output, (const float4*)input, n4, alpha);
    }

    if (remainder > 0) {
        int start = n4 * 4;
        int threads = 256;
        int blocks = (remainder + threads - 1) / threads;
        elu_kernel_scalar<<<blocks, threads, 0, stream>>>(
            output + start, input + start, remainder, alpha);
    }
}
