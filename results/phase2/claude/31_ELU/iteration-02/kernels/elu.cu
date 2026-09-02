#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* __restrict__ output,
                                const float4* __restrict__ input,
                                float alpha, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride) {
        float4 in = __ldg(input + i);
        float4 out;
        out.x = in.x > 0.0f ? in.x : alpha * (__expf(in.x) - 1.0f);
        out.y = in.y > 0.0f ? in.y : alpha * (__expf(in.y) - 1.0f);
        out.z = in.z > 0.0f ? in.z : alpha * (__expf(in.z) - 1.0f);
        out.w = in.w > 0.0f ? in.w : alpha * (__expf(in.w) - 1.0f);
        output[i] = out;
    }
}

__global__ void elu_kernel_tail(float* __restrict__ output,
                                const float* __restrict__ input,
                                float alpha, int start, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x + start;
    if (idx < n) {
        float val = input[idx];
        output[idx] = val > 0.0f ? val : alpha * (__expf(val) - 1.0f);
    }
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 512;
    int grid = (n4 + block - 1) / block;
    if (grid > 0) {
        elu_kernel_vec4<<<grid, block, 0, stream>>>(
            reinterpret_cast<float4*>(output),
            reinterpret_cast<const float4*>(input),
            alpha, n4);
    }
    int tail_start = n4 * 4;
    int tail = n - tail_start;
    if (tail > 0) {
        elu_kernel_tail<<<1, tail, 0, stream>>>(output, input, alpha, tail_start, n);
    }
}
