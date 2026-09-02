#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__global__ void argmax_dim1_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int batch_size, int dim1, int dim2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * dim2;
    
    if (idx >= total) return;
    
    int b = idx / dim2;
    int d2 = idx % dim2;
    
    const float* base = input + (int64_t)b * dim1 * dim2 + d2;
    
    float max_val = base[0];
    int64_t max_idx = 0;
    
    for (int d1 = 1; d1 < dim1; d1++) {
        float val = base[(int64_t)d1 * dim2];
        if (val > max_val) {
            max_val = val;
            max_idx = d1;
        }
    }
    
    output[idx] = max_idx;
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    int total = batch_size * dim2;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    
    argmax_dim1_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch_size, dim1, dim2
    );
}
