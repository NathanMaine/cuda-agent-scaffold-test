#include <cuda_runtime.h>
#include <stdint.h>

__global__ void argmax_dim1_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int batch_size, int dim1, int dim2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * dim2;
    
    for (; idx < total; idx += blockDim.x * gridDim.x) {
        int b = idx / dim2;
        int d2 = idx % dim2;
        
        const float* base = input + (int64_t)b * dim1 * dim2 + d2;
        int64_t stride = (int64_t)dim2;
        
        float max_val = base[0];
        int best = 0;
        
        // Process 4 elements at a time
        int d1 = 1;
        for (; d1 + 3 < dim1; d1 += 4) {
            float v0 = base[(int64_t)d1 * stride];
            float v1 = base[(int64_t)(d1+1) * stride];
            float v2 = base[(int64_t)(d1+2) * stride];
            float v3 = base[(int64_t)(d1+3) * stride];
            
            if (v0 > max_val) { max_val = v0; best = d1; }
            if (v1 > max_val) { max_val = v1; best = d1+1; }
            if (v2 > max_val) { max_val = v2; best = d1+2; }
            if (v3 > max_val) { max_val = v3; best = d1+3; }
        }
        // Handle remainder
        for (; d1 < dim1; d1++) {
            float val = base[(int64_t)d1 * stride];
            if (val > max_val) { max_val = val; best = d1; }
        }
        
        output[idx] = (int64_t)best;
    }
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    int total = batch_size * dim2;
    int block_size = 512;
    int grid_size = (total + block_size - 1) / block_size;
    // Cap grid size for better occupancy
    if (grid_size > 65535) grid_size = 65535;
    
    argmax_dim1_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch_size, dim1, dim2
    );
}
