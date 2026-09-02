#include <cuda_runtime.h>

// Persistent kernel: grid size = num_SMs * blocks_per_SM
// Each thread processes multiple float4 elements
__global__ void sigmoid_persistent(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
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

// Unrolled version: process 4 float4s per iteration for better ILP
__global__ void sigmoid_persistent_unrolled(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    int i = idx;
    // Process 4 elements at a time for instruction-level parallelism
    for (; i + 3*stride < n4; i += 4*stride) {
        float4 v0 = input[i];
        float4 v1 = input[i + stride];
        float4 v2 = input[i + 2*stride];
        float4 v3 = input[i + 3*stride];
        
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
    // Handle remaining elements
    for (; i < n4; i += stride) {
        float4 val = input[i];
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        output[i] = val;
    }
}

// Scalar fallback for non-aligned sizes
__global__ void sigmoid_scalar(float* __restrict__ output, const float* __restrict__ input, int n) {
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
        
        if (config == 0) {
            // Persistent kernel with 256 threads
            int threads = 256;
            int blocks = 1184; // ~148 SMs * 8 blocks
            if (n4 < blocks * threads) {
                blocks = (n4 + threads - 1) / threads;
            }
            sigmoid_persistent<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 1) {
            // Unrolled persistent kernel with 256 threads
            int threads = 256;
            int blocks = 1184;
            if (n4 < blocks * threads) {
                blocks = (n4 + threads - 1) / threads;
            }
            sigmoid_persistent_unrolled<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 2) {
            // 512 threads
            int threads = 512;
            int blocks = 592;
            if (n4 < blocks * threads) {
                blocks = (n4 + threads - 1) / threads;
            }
            sigmoid_persistent<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else {
            // 128 threads
            int threads = 128;
            int blocks = 2368;
            if (n4 < blocks * threads) {
                blocks = (n4 + threads - 1) / threads;
            }
            sigmoid_persistent<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        }
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        sigmoid_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
