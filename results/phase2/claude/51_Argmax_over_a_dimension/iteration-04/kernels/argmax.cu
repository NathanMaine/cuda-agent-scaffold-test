#include <cuda_runtime.h>
#include <stdint.h>

// Tiled approach: each block handles TILE_D2 output elements
// Threads load tiles of input into shared memory (coalesced),
// then reduce from shared memory
#define TILE_D2 128
#define CHUNK 32

__global__ void argmax_dim1_tiled_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int batch_size, int dim1, int dim2
) {
    // Block handles d2 range [block_d2_start, block_d2_start + TILE_D2)
    int block_d2_start = blockIdx.x * TILE_D2;
    int b = blockIdx.y;
    
    int tid = threadIdx.x; // 0..TILE_D2-1
    int local_d2 = tid;
    int global_d2 = block_d2_start + local_d2;
    
    if (b >= batch_size) return;
    
    const float* batch_base = input + (int64_t)b * dim1 * dim2;
    
    float max_val = -1e38f;
    int best_idx = 0;
    
    bool valid = (global_d2 < dim2);
    
    // Iterate over dim1, each thread tracks its own max
    for (int d1 = 0; d1 < dim1; d1++) {
        if (valid) {
            float val = batch_base[(int64_t)d1 * dim2 + global_d2];
            if (val > max_val) {
                max_val = val;
                best_idx = d1;
            }
        }
    }
    
    if (valid) {
        output[(int64_t)b * dim2 + global_d2] = (int64_t)best_idx;
    }
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    dim3 block(TILE_D2);
    dim3 grid((dim2 + TILE_D2 - 1) / TILE_D2, batch_size);
    
    argmax_dim1_tiled_kernel<<<grid, block, 0, stream>>>(
        input, output, batch_size, dim1, dim2
    );
}
