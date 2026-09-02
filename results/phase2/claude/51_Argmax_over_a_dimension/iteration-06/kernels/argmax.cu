#include <cuda_runtime.h>
#include <stdint.h>

__global__ void argmax_dim1_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int dim1, int dim2
) {
    int d2 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    
    if (d2 >= dim2) return;
    
    const float* base = input + (int64_t)b * dim1 * dim2 + d2;
    int64_t stride = (int64_t)dim2;
    
    float max_val = __ldg(base);
    int best = 0;
    
    const float* ptr = base + stride;
    
    #pragma unroll 8
    for (int d1 = 1; d1 < dim1; d1++, ptr += stride) {
        float val = __ldg(ptr);
        if (val > max_val) {
            max_val = val;
            best = d1;
        }
    }
    
    output[(int64_t)b * dim2 + d2] = (int64_t)best;
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    int block_size = 256;
    dim3 grid((dim2 + block_size - 1) / block_size, batch_size);
    
    argmax_dim1_kernel<<<grid, block_size, 0, stream>>>(
        input, output, dim1, dim2
    );
}
