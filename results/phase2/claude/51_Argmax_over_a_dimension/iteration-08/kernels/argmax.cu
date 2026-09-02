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
    
    const float* ptr = input + (int64_t)b * dim1 * dim2 + d2;
    const int stride = dim2;
    
    float max_val = *ptr;
    int best = 0;
    ptr += stride;
    
    int d1 = 1;
    for (; d1 + 3 < dim1; d1 += 4) {
        float v0 = ptr[0];
        float v1 = ptr[stride];
        float v2 = ptr[2 * stride];
        float v3 = ptr[3 * stride];
        ptr += 4 * stride;
        
        if (v0 > max_val) { max_val = v0; best = d1; }
        if (v1 > max_val) { max_val = v1; best = d1 + 1; }
        if (v2 > max_val) { max_val = v2; best = d1 + 2; }
        if (v3 > max_val) { max_val = v3; best = d1 + 3; }
    }
    for (; d1 < dim1; d1++) {
        float val = *ptr;
        ptr += stride;
        if (val > max_val) { max_val = val; best = d1; }
    }
    
    output[(int64_t)b * dim2 + d2] = (int64_t)best;
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    int block_size = 512;
    dim3 grid((dim2 + block_size - 1) / block_size, batch_size);
    
    argmax_dim1_kernel<<<grid, block_size, 0, stream>>>(
        input, output, dim1, dim2
    );
}
