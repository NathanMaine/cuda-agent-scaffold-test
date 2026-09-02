#include <cuda_runtime.h>

#define BLOCK_SIZE 256

__global__ void argmax_kernel_opt(
    int64_t* output,
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    int col = blockIdx.x;
    int batch_idx = blockIdx.y;
    
    if (col >= dim2 || batch_idx >= batch) return;
    
    const float* base = input + (size_t)batch_idx * dim1 * dim2 + col;
    int tid = threadIdx.x;
    
    float max_val = -INFINITY;
    int max_idx = 0;
    
    for (int i = 0; i < dim1 / BLOCK_SIZE; i++) {
        int row = tid + i * BLOCK_SIZE;
        float val = base[(size_t)row * dim2];
        if (val > max_val) {
            max_val = val;
            max_idx = row;
        }
    }
    
    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, max_val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFF, max_idx, offset);
        if (other_val > max_val) {
            max_val = other_val;
            max_idx = other_idx;
        }
    }
    
    __shared__ float warp_max[8];
    __shared__ int warp_idx[8];
    
    int warp_id = tid >> 5;
    int lane = tid & 31;
    
    if (lane == 0) {
        warp_max[warp_id] = max_val;
        warp_idx[warp_id] = max_idx;
    }
    
    __syncthreads();
    
    if (warp_id == 0) {
        float val = (lane < 8) ? warp_max[lane] : -INFINITY;
        int idx = (lane < 8) ? warp_idx[lane] : 0;
        
        for (int offset = 4; offset > 0; offset >>= 1) {
            float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
            int other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
            if (other_val > val) {
                val = other_val;
                idx = other_idx;
            }
        }
        
        if (lane == 0) {
            output[batch_idx * dim2 + col] = (int64_t)idx;
        }
    }
}

extern "C" void argmax_launcher(
    int64_t* output,
    const float* input,
    int batch,
    int dim1,
    int dim2,
    int config,
    cudaStream_t stream
) {
    dim3 grid(dim2, batch);
    argmax_kernel_opt<<<grid, 256, 0, stream>>>(output, input, batch, dim1, dim2);
}
