#include <cuda_runtime.h>

__global__ void sigmoid_kernel_vec4(float* __restrict__ output,
                                    const float* __restrict__ input,
                                    int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n4) {
        float4 in = __ldg(reinterpret_cast<const float4*>(input) + idx);
        float4 out;
        out.x = 1.0f / (1.0f + __expf(-in.x));
        out.y = 1.0f / (1.0f + __expf(-in.y));
        out.z = 1.0f / (1.0f + __expf(-in.z));
        out.w = 1.0f / (1.0f + __expf(-in.w));
        reinterpret_cast<float4*>(output)[idx] = out;
    }
}

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int size,
    cudaStream_t stream
) {
    int n4 = size / 4;
    const int block_size = 512;
    int num_blocks = (n4 + block_size - 1) / block_size;
    sigmoid_kernel_vec4<<<num_blocks, block_size, 0, stream>>>(output, input, n4);
}
