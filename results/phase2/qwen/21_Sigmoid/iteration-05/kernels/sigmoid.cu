#include <cuda_runtime.h>

// One float4 per thread with __ldg for read-only path
__global__ void sigmoid_vec4_ldg(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 val = __ldg(&input[idx]);
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        output[idx] = val;
    }
}

// Two float4 per thread - reduces thread count by half, better for large grids
__global__ void sigmoid_vec4x2(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride) {
        float4 val = __ldg(&input[i]);
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        output[i] = val;
    }
}

// 4 float4 per thread with unrolling
__global__ void sigmoid_vec4x4(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    int i = idx;
    for (; i + 3*stride < n4; i += 4*stride) {
        float4 v0 = __ldg(&input[i]);
        float4 v1 = __ldg(&input[i + stride]);
        float4 v2 = __ldg(&input[i + 2*stride]);
        float4 v3 = __ldg(&input[i + 3*stride]);
        
        v0.x = 1.0f / (1.0f + __expf(-v0.x));
        v0.y = 1.0f / (1.0f + __expf(-v0.y));
        v0.z = 1.0f / (1.0f + __expf(-v0.z));
        v0.w = 1.0f / (1.0f + __expf(-v0.w));
        
        v1.x = 1.0f / (1.0f + __expf(-v1.x));
        v1.y = 1.0f / (1.0f + __expf(-v1.y));
        v1.z = 1.0f / (1.0f + __expf(-v1.z));
        v1.w = 1.0f / (1.0f + __expf(-v1.w));
        
        v2.x = 1.0f / (1.0f + __expf(-v2.x));
        v2.y = 1.0f / (1.0f + __expf(-v2.y));
        v2.z = 1.0f / (1.0f + __expf(-v2.z));
        v2.w = 1.0f / (1.0f + __expf(-v2.w));
        
        v3.x = 1.0f / (1.0f + __expf(-v3.x));
        v3.y = 1.0f / (1.0f + __expf(-v3.y));
        v3.z = 1.0f / (1.0f + __expf(-v3.z));
        v3.w = 1.0f / (1.0f + __expf(-v3.w));
        
        output[i] = v0;
        output[i + stride] = v1;
        output[i + 2*stride] = v2;
        output[i + 3*stride] = v3;
    }
    for (; i < n4; i += stride) {
        float4 val = __ldg(&input[i]);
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
            // One float4 per thread, 256 threads
            int threads = 256;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_ldg<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 1) {
            // Grid-stride, 2048 blocks, 256 threads
            int threads = 256;
            int blocks = 2048;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4x2<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 2) {
            // 4x unrolled, 1024 blocks, 256 threads
            int threads = 256;
            int blocks = 1024;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4x4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 3) {
            // One float4 per thread, 512 threads
            int threads = 512;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_ldg<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 4) {
            // Grid-stride, 4096 blocks, 256 threads
            int threads = 256;
            int blocks = 4096;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4x2<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else {
            // One float4 per thread, 128 threads
            int threads = 128;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_vec4_ldg<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        }
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        sigmoid_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
