#include <cuda_runtime.h>

__global__ void sigmoid_kernel_vec4(float* __restrict__ output,
                                    const float* __restrict__ input,
                                    int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread processes 2 float4s (8 floats) for better ILP
    int idx2 = idx * 2;
    
    if (idx2 < n4) {
        float4 in0 = __ldg(reinterpret_cast<const float4*>(input) + idx2);
        float4 out0;
        out0.x = 1.0f / (1.0f + __expf(-in0.x));
        out0.y = 1.0f / (1.0f + __expf(-in0.y));
        out0.z = 1.0f / (1.0f + __expf(-in0.z));
        out0.w = 1.0f / (1.0f + __expf(-in0.w));
        reinterpret_cast<float4*>(output)[idx2] = out0;
    }
    
    if (idx2 + 1 < n4) {
        float4 in1 = __ldg(reinterpret_cast<const float4*>(input) + idx2 + 1);
        float4 out1;
        out1.x = 1.0f / (1.0f + __expf(-in1.x));
        out1.y = 1.0f / (1.0f + __expf(-in1.y));
        out1.z = 1.0f / (1.0f + __expf(-in1.z));
        out1.w = 1.0f / (1.0f + __expf(-in1.w));
        reinterpret_cast<float4*>(output)[idx2 + 1] = out1;
    }
}

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int size,
    cudaStream_t stream
) {
    int n4 = size / 4;
    // Each thread handles 2 float4s = 8 elements
    int num_threads_needed = (n4 + 1) / 2;
    const int block_size = 256;
    int num_blocks = (num_threads_needed + block_size - 1) / block_size;
    sigmoid_kernel_vec4<<<num_blocks, block_size, 0, stream>>>(output, input, n4);
}
