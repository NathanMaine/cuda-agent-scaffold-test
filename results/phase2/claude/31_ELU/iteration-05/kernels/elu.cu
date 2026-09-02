#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* __restrict__ output,
                                const float4* __restrict__ input,
                                float alpha, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    
    float4 in = input[idx];
    float4 out;
    // Branchless: positive part + negative part
    out.x = fmaxf(in.x, 0.0f) + fminf(alpha * __expf(in.x) - alpha, 0.0f);
    out.y = fmaxf(in.y, 0.0f) + fminf(alpha * __expf(in.y) - alpha, 0.0f);
    out.z = fmaxf(in.z, 0.0f) + fminf(alpha * __expf(in.z) - alpha, 0.0f);
    out.w = fmaxf(in.w, 0.0f) + fminf(alpha * __expf(in.w) - alpha, 0.0f);
    output[idx] = out;
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 512;
    int grid = (n4 + block - 1) / block;
    elu_kernel_vec4<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(output),
        reinterpret_cast<const float4*>(input),
        alpha, n4);
}
