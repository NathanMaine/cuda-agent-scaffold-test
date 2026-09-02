#include <cuda_runtime.h>
#include <math.h>

__global__ void sigmoid_kernel_vec4(float* __restrict__ output,
                                    const float* __restrict__ input,
                                    int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    int n4 = n / 4;
    
    // Process 4 elements at a time with float4
    for (int i = tid; i < n4; i += stride) {
        float4 in = reinterpret_cast<const float4*>(input)[i];
        float4 out;
        out.x = 1.0f / (1.0f + __expf(-in.x));
        out.y = 1.0f / (1.0f + __expf(-in.y));
        out.z = 1.0f / (1.0f + __expf(-in.z));
        out.w = 1.0f / (1.0f + __expf(-in.w));
        reinterpret_cast<float4*>(output)[i] = out;
    }
    
    // Handle remainder
    int base = n4 * 4;
    for (int i = base + tid; i < n; i += stride) {
        output[i] = 1.0f / (1.0f + __expf(-input[i]));
    }
}

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int size,
    cudaStream_t stream
) {
    const int block_size = 256;
    int n4 = size / 4;
    int num_blocks = (n4 + block_size - 1) / block_size;
    // Cap blocks for good occupancy
    if (num_blocks > 65535) num_blocks = 65535;
    
    sigmoid_kernel_vec4<<<num_blocks, block_size, 0, stream>>>(output, input, size);
}
