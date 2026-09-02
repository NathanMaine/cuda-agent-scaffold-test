#include <cuda_runtime.h>

__global__ void axpby_kernel(float4* __restrict__ output,
                            const float4* __restrict__ a,
                            const float4* __restrict__ b,
                            float alpha,
                            int n4) {
    int idx = threadIdx.x;
    if (idx < n4) {
        float4 va = a[idx];
        float4 vb = b[idx];
        float4 result;
        result.x = alpha * va.x + vb.x;
        result.y = alpha * va.y + vb.y;
        result.z = alpha * va.z + vb.z;
        result.w = alpha * va.w + vb.w;
        output[idx] = result;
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
    int n4 = n / 4;
    axpby_kernel<<<1, 32, 0, stream>>>(
        (float4*)output, (float4*)a, (float4*)b, alpha, n4);
}
