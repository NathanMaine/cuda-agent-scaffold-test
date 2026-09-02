#include <cuda_runtime.h>
#include <math.h>

__global__ void elu_kernel_vec4(float* __restrict__ output,
                                const float* __restrict__ input,
                                float alpha, int n) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int stride = blockDim.x * gridDim.x * 4;
    
    for (int i = idx; i < n - 3; i += stride) {
        float4 in = *reinterpret_cast<const float4*>(input + i);
        float4 out;
        out.x = in.x > 0.0f ? in.x : alpha * (__expf(in.x) - 1.0f);
        out.y = in.y > 0.0f ? in.y : alpha * (__expf(in.y) - 1.0f);
        out.z = in.z > 0.0f ? in.z : alpha * (__expf(in.z) - 1.0f);
        out.w = in.w > 0.0f ? in.w : alpha * (__expf(in.w) - 1.0f);
        *reinterpret_cast<float4*>(output + i) = out;
    }
    
    // Handle remaining elements
    int tail_start = (n / 4) * 4;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tail_start + tid; i < n; i += blockDim.x * gridDim.x) {
        float val = input[i];
        output[i] = val > 0.0f ? val : alpha * (__expf(val) - 1.0f);
    }
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    const int block = 256;
    int vec_n = (n + 3) / 4;
    int grid = min((vec_n + block - 1) / block, 65535);
    elu_kernel_vec4<<<grid, block, 0, stream>>>(output, input, alpha, n);
}
