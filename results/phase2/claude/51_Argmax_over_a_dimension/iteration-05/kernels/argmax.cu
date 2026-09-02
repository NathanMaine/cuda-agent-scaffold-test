#include <cuda_runtime.h>
#include <stdint.h>

#define TILE_D2 32
#define RED_THREADS 8

__global__ void argmax_dim1_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int batch_size, int dim1, int dim2
) {
    int d2_base = blockIdx.x * TILE_D2;
    int b = blockIdx.y;
    int tx = threadIdx.x; // 0..31 - d2 offset (coalesced)
    int ty = threadIdx.y; // 0..7 - reduction thread
    
    int global_d2 = d2_base + tx;
    
    const float* base = input + (int64_t)b * dim1 * dim2 + global_d2;
    
    // Each ty handles a chunk of dim1
    int chunk = (dim1 + RED_THREADS - 1) / RED_THREADS;
    int start = ty * chunk;
    int end = start + chunk;
    if (end > dim1) end = dim1;
    
    float max_val = -1e38f;
    int best = 0;
    
    if (global_d2 < dim2) {
        for (int d1 = start; d1 < end; d1++) {
            float val = base[(int64_t)d1 * dim2];
            if (val > max_val) {
                max_val = val;
                best = d1;
            }
        }
    }
    
    // Shared memory reduction across ty
    // Layout: [RED_THREADS][TILE_D2+1] to avoid bank conflicts
    __shared__ float s_val[RED_THREADS][TILE_D2 + 1];
    __shared__ int s_idx[RED_THREADS][TILE_D2 + 1];
    
    s_val[ty][tx] = max_val;
    s_idx[ty][tx] = best;
    __syncthreads();
    
    // Reduction by ty=0 thread
    if (ty == 0 && global_d2 < dim2) {
        float final_max = s_val[0][tx];
        int final_idx = s_idx[0][tx];
        
        #pragma unroll
        for (int i = 1; i < RED_THREADS; i++) {
            float v = s_val[i][tx];
            int idx = s_idx[i][tx];
            if (v > final_max) {
                final_max = v;
                final_idx = idx;
            }
        }
        
        output[(int64_t)b * dim2 + global_d2] = (int64_t)final_idx;
    }
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    dim3 block(TILE_D2, RED_THREADS);  // 32 x 8 = 256 threads
    dim3 grid((dim2 + TILE_D2 - 1) / TILE_D2, batch_size);
    
    argmax_dim1_kernel<<<grid, block, 0, stream>>>(
        input, output, batch_size, dim1, dim2
    );
}
