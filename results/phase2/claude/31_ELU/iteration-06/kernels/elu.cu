#include <cuda_runtime.h>

__global__ __launch_bounds__(128)
void elu_kernel_vec4(float4* __restrict__ output,
                     const float4* __restrict__ input,
                     float alpha, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n4) return;
    
    float4 in = input[idx];
    float4 out;
    out.x = in.x > 0.0f ? in.x : alpha * __expf(in.x) - alpha;
    out.y = in.y > 0.0f ? in.y : alpha * __expf(in.y) - alpha;
    out.z = in.z > 0.0f ? in.z : alpha * __expf(in.z) - alpha;
    out.w = in.w > 0.0f ? in.w : alpha * __expf(in.w) - alpha;
    output[idx] = out;
}

extern "C" void elu_inplace_launcher(float* data, float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 128;
    int grid = (n4 + block - 1) / block;
    float4* data4 = reinterpret_cast<float4*>(data);
    elu_kernel_vec4<<<grid, block, 0, stream>>>(data4, data4, alpha, n4);
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 128;
    int grid = (n4 + block - 1) / block;
    elu_kernel_vec4<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(output),
        reinterpret_cast<const float4*>(input),
        alpha, n4);
}
