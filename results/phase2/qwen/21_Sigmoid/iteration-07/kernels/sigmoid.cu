#include <cuda_runtime.h>

// One float4 per thread, 1024 threads per block
__global__ void sigmoid_vec4_1024(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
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

// One float4 per thread, 256 threads per block
__global__ void sigmoid_vec4_256(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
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

// Grid-stride with 256 threads, tuned block count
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
            // One float4 per thread, 1024 threads
            int threads = 1024;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_1024<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 1) {
            // One float4 per thread, 256 threads
            int threads = 256;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_256<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 2) {
            // Grid-stride, 512 blocks, 256 threads
            int threads = 256;
            int blocks = 512;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_gridstride<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 3) {
            // Grid-stride, 1024 blocks, 256 threads
            int threads = 256;
            int blocks = 1024;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_gridstride<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 4) {
            // Grid-stride, 2048 blocks, 256 threads
            int threads = 256;
            int blocks = 2048;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_gridstride<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else {
            // One float4 per thread, 512 threads
            int threads = 512;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_1024<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        }
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        sigmoid_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
