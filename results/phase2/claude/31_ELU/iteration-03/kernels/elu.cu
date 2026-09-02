#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* __restrict__ output,
                                const float4* __restrict__ input,
                                float alpha, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Process 2 float4s per iteration for ILP
    for (int i = idx; i < n4; i += stride) {
        float4 in = __ldg(input + i);
        float4 out;
        out.x = in.x > 0.0f ? in.x : alpha * __expf(in.x) - alpha;
        out.y = in.y > 0.0f ? in.y : alpha * __expf(in.y) - alpha;
        out.z = in.z > 0.0f ? in.z : alpha * __expf(in.z) - alpha;
        out.w = in.w > 0.0f ? in.w : alpha * __expf(in.w) - alpha;
        output[i] = out;
    }
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 256;
    // Use enough blocks to saturate SMs but not too many
    int grid = (n4 + block - 1) / block;
    elu_kernel_vec4<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(output),
        reinterpret_cast<const float4*>(input),
        alpha, n4);
}
