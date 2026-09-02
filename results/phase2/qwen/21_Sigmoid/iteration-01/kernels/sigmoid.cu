#include <cuda_runtime.h>
#include <cuda_fp16.h>

__global__ void sigmoid_kernel_vec4(float4* output, const float4* input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n4; i += stride) {
        float4 val = input[i];
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        output[i] = val;
    }
}

__global__ void sigmoid_kernel_scalar(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        output[i] = 1.0f / (1.0f + __expf(-input[i]));
    }
}

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int n,
    int config,
    cudaStream_t stream
) {
    if (n % 4 == 0) {
        int n4 = n / 4;
        int threads = 256;
        int blocks = (n4 + threads - 1) / threads;
        // Cap blocks to avoid excessive grid size
        int max_blocks = 65535;
        if (blocks > max_blocks) blocks = max_blocks;
        sigmoid_kernel_vec4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        int max_blocks = 65535;
        if (blocks > max_blocks) blocks = max_blocks;
        sigmoid_kernel_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
