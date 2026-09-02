#include <cuda_runtime.h>

__global__ void sigmoid_kernel_vec4(float* __restrict__ output,
                                    const float* __restrict__ input,
                                    int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride) {
        float4 in = reinterpret_cast<const float4*>(input)[i];
        float4 out;
        out.x = 1.0f / (1.0f + __expf(-in.x));
        out.y = 1.0f / (1.0f + __expf(-in.y));
        out.z = 1.0f / (1.0f + __expf(-in.z));
        out.w = 1.0f / (1.0f + __expf(-in.w));
        reinterpret_cast<float4*>(output)[i] = out;
    }
}

// Process 8 float4s per thread for better ILP
__global__ void sigmoid_kernel_vec4_unroll(float* __restrict__ output,
                                           const float* __restrict__ input,
                                           int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    for (int i = idx; i < n4; i += stride * 4) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int pos = i + j * stride;
            if (pos < n4) {
                float4 in = reinterpret_cast<const float4*>(input)[pos];
                float4 out;
                out.x = 1.0f / (1.0f + __expf(-in.x));
                out.y = 1.0f / (1.0f + __expf(-in.y));
                out.z = 1.0f / (1.0f + __expf(-in.z));
                out.w = 1.0f / (1.0f + __expf(-in.w));
                reinterpret_cast<float4*>(output)[pos] = out;
            }
        }
    }
}

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int size,
    int config,
    cudaStream_t stream
) {
    int n4 = size / 4;
    
    if (config == 0) {
        // Simple vec4 with large grid
        const int block_size = 512;
        int num_blocks = (n4 + block_size - 1) / block_size;
        if (num_blocks > 2048) num_blocks = 2048;
        sigmoid_kernel_vec4<<<num_blocks, block_size, 0, stream>>>(output, input, n4);
    } else {
        // Unrolled version
        const int block_size = 256;
        int num_blocks = (n4 + block_size * 4 - 1) / (block_size * 4);
        if (num_blocks > 2048) num_blocks = 2048;
        sigmoid_kernel_vec4_unroll<<<num_blocks, block_size, 0, stream>>>(output, input, n4);
    }
}
