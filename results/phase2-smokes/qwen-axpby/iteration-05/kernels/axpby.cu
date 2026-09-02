#include <cuda_runtime.h>

// Config 0: grid-stride, 128 threads
__global__ void axpby_gridstride(float* __restrict__ out,
                                 const float* __restrict__ a,
                                 const float* __restrict__ b,
                                 float alpha,
                                 int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < n; i += stride) {
        out[i] = alpha * a[i] + b[i];
    }
}

// Config 1: single block, 128 threads, one element per thread (no loop)
__global__ void axpby_single128(float* __restrict__ out,
                                const float* __restrict__ a,
                                const float* __restrict__ b,
                                float alpha,
                                int n) {
    int i = threadIdx.x;
    if (i < n) {
        out[i] = alpha * a[i] + b[i];
    }
}

// Config 2: single block, 256 threads
__global__ void axpby_single256(float* __restrict__ out,
                                const float* __restrict__ a,
                                const float* __restrict__ b,
                                float alpha,
                                int n) {
    int i = threadIdx.x;
    if (i < n) {
        out[i] = alpha * a[i] + b[i];
    }
}

// Config 3: vectorized float4, single block, 32 threads for 128 elements
__global__ void axpby_vec4(float* __restrict__ out,
                           const float* __restrict__ a,
                           const float* __restrict__ b,
                           float alpha,
                           int n) {
    int i = threadIdx.x * 4;
    if (i + 3 < n) {
        float4 va = *reinterpret_cast<const float4*>(a + i);
        float4 vb = *reinterpret_cast<const float4*>(b + i);
        float4 vo;
        vo.x = alpha * va.x + vb.x;
        vo.y = alpha * va.y + vb.y;
        vo.z = alpha * va.z + vb.z;
        vo.w = alpha * va.w + vb.w;
        *reinterpret_cast<float4*>(out + i) = vo;
    } else {
        for (int j = i; j < n; j++) {
            out[j] = alpha * a[j] + b[j];
        }
    }
}

// Config 4: minimal - no bounds check, exactly 128 threads for 128 elements
__global__ void axpby_minimal(float* __restrict__ out,
                              const float* __restrict__ a,
                              const float* __restrict__ b,
                              float alpha) {
    int i = threadIdx.x;
    out[i] = alpha * a[i] + b[i];
}

// Config 5: vectorized float4, no bounds check, exactly 32 threads for 128 elements
__global__ void axpby_vec4_minimal(float* __restrict__ out,
                                   const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float alpha) {
    int i = threadIdx.x * 4;
    float4 va = *reinterpret_cast<const float4*>(a + i);
    float4 vb = *reinterpret_cast<const float4*>(b + i);
    float4 vo;
    vo.x = alpha * va.x + vb.x;
    vo.y = alpha * va.y + vb.y;
    vo.z = alpha * va.z + vb.z;
    vo.w = alpha * va.w + vb.w;
    *reinterpret_cast<float4*>(out + i) = vo;
}

extern "C" void axpby_launcher(float* out,
                               const float* a,
                               const float* b,
                               float alpha,
                               int n,
                               int config,
                               cudaStream_t stream) {
    switch (config) {
        case 0: {
            int threads = 128;
            int blocks = (n + threads - 1) / threads;
            if (blocks < 1) blocks = 1;
            axpby_gridstride<<<blocks, threads, 0, stream>>>(out, a, b, alpha, n);
            break;
        }
        case 1: {
            axpby_single128<<<1, 128, 0, stream>>>(out, a, b, alpha, n);
            break;
        }
        case 2: {
            axpby_single256<<<1, 256, 0, stream>>>(out, a, b, alpha, n);
            break;
        }
        case 3: {
            int threads = (n + 3) / 4;
            if (threads < 1) threads = 1;
            if (threads > 256) threads = 256;
            axpby_vec4<<<1, threads, 0, stream>>>(out, a, b, alpha, n);
            break;
        }
        case 4: {
            axpby_minimal<<<1, 128, 0, stream>>>(out, a, b, alpha);
            break;
        }
        case 5: {
            // Only valid when n == 128 exactly
            axpby_vec4_minimal<<<1, 32, 0, stream>>>(out, a, b, alpha);
            break;
        }
        default: {
            int threads = 128;
            int blocks = (n + threads - 1) / threads;
            if (blocks < 1) blocks = 1;
            axpby_gridstride<<<blocks, threads, 0, stream>>>(out, a, b, alpha, n);
            break;
        }
    }
}
