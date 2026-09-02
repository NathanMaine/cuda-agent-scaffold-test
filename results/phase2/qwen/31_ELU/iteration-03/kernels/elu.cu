#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* __restrict__ output, const float4* __restrict__ input, int n4, int n, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride) {
        float4 v = __ldg(&input[i]);
        float4 r;
        r.x = (v.x > 0.0f) ? v.x : alpha * (expf(v.x) - 1.0f);
        r.y = (v.y > 0.0f) ? v.y : alpha * (expf(v.y) - 1.0f);
        r.z = (v.z > 0.0f) ? v.z : alpha * (expf(v.z) - 1.0f);
        r.w = (v.w > 0.0f) ? v.w : alpha * (expf(v.w) - 1.0f);
        output[i] = r;
    }
    
    int rem_start = n4 * 4;
    for (int i = rem_start + idx; i < n; i += stride) {
        float v = __ldg(&((const float*)input)[i]);
        ((float*)output)[i] = (v > 0.0f) ? v : alpha * (expf(v) - 1.0f);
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
    int threads = 512;
    int blocks = (n4 + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    
    elu_kernel_vec4<<<blocks, threads, 0, stream>>>(
        (float4*)output, (const float4*)input, n4, n, alpha);
}
