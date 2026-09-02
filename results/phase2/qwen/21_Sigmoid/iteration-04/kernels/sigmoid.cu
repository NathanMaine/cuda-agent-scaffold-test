#include <cuda_runtime.h>

// Simple one-element-per-thread kernel with float4
__global__ void sigmoid_vec4(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 val = input[idx];
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        output[idx] = val;
    }
}

// Grid-stride with reasonable grid size
__global__ void sigmoid_gridstride(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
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

// Scalar fallback
__global__ void sigmoid_scalar(float* __restrict__ output, const float* __restrict__ input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = 1.0f / (1.0f + __expf(-input[idx]));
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
        
        if (config == 0) {
            // One element per thread, 256 threads per block
            int threads = 256;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 1) {
            // Grid-stride with 1024 blocks
            int threads = 256;
            int blocks = 1024;
            if (n4 < blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_gridstride<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 2) {
            // One element per thread, 512 threads per block
            int threads = 512;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 3) {
            // Grid-stride with 4096 blocks
            int threads = 256;
            int blocks = 4096;
            if (n4 < blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_gridstride<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else {
            // One element per thread, 128 threads per block
            int threads = 128;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        }
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        sigmoid_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
