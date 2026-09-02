#include <cuda_runtime.h>

// Streaming kernel: use __ldcs (streaming load) and __stcs (streaming store) to bypass L2
__global__ void sigmoid_stream(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 val = __ldcs(&input[idx]);
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        __stcs(&output[idx], val);
    }
}

// 2 float4 per thread with streaming
__global__ void sigmoid_stream2(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride) {
        float4 val = __ldcs(&input[i]);
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        __stcs(&output[i], val);
    }
}

// 4 float4 per thread with streaming and unrolling
__global__ void sigmoid_stream4(float4* __restrict__ output, const float4* __restrict__ input, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    int i = idx;
    for (; i + 3*stride < n4; i += 4*stride) {
        float4 v0 = __ldcs(&input[i]);
        float4 v1 = __ldcs(&input[i + stride]);
        float4 v2 = __ldcs(&input[i + 2*stride]);
        float4 v3 = __ldcs(&input[i + 3*stride]);
        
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
        
        __stcs(&output[i], v0);
        __stcs(&output[i + stride], v1);
        __stcs(&output[i + 2*stride], v2);
        __stcs(&output[i + 3*stride], v3);
    }
    for (; i < n4; i += stride) {
        float4 val = __ldcs(&input[i]);
        val.x = 1.0f / (1.0f + __expf(-val.x));
        val.y = 1.0f / (1.0f + __expf(-val.y));
        val.z = 1.0f / (1.0f + __expf(-val.z));
        val.w = 1.0f / (1.0f + __expf(-val.w));
        __stcs(&output[i], val);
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
            // Streaming, one per thread, 256 threads
            int threads = 256;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_stream<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 1) {
            // Streaming, grid-stride 2048 blocks
            int threads = 256;
            int blocks = 2048;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_stream2<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 2) {
            // Streaming, 4x unrolled, 1024 blocks
            int threads = 256;
            int blocks = 1024;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_stream4<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 3) {
            // Streaming, one per thread, 512 threads
            int threads = 512;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_stream<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else if (config == 4) {
            // Streaming, grid-stride 4096 blocks
            int threads = 256;
            int blocks = 4096;
            if (n4 < (long long)blocks * threads) blocks = (n4 + threads - 1) / threads;
            sigmoid_stream2<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        } else {
            // Streaming, one per thread, 128 threads
            int threads = 128;
            int blocks = (n4 + threads - 1) / threads;
            sigmoid_stream<<<blocks, threads, 0, stream>>>((float4*)output, (const float4*)input, n4);
        }
    } else {
        int threads = 256;
        int blocks = (n + threads - 1) / threads;
        sigmoid_scalar<<<blocks, threads, 0, stream>>>(output, input, n);
    }
}
