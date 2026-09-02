#include <cuda_runtime.h>
#include <stdint.h>

// Each warp handles one output element (b, d2)
// 32 threads cooperate to find argmax over dim1=4096
// Each thread handles dim1/32 = 128 elements
__global__ void argmax_dim1_warp_kernel(
    const float* __restrict__ input,
    int64_t* __restrict__ output,
    int batch_size, int dim1, int dim2
) {
    // Each warp handles one output element
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    int total = batch_size * dim2;
    
    if (warp_id >= total) return;
    
    int b = warp_id / dim2;
    int d2 = warp_id % dim2;
    
    const float* base = input + (int64_t)b * dim1 * dim2 + d2;
    
    // Each lane handles a chunk of dim1
    int chunk = (dim1 + 31) / 32;
    int start = lane * chunk;
    int end = start + chunk;
    if (end > dim1) end = dim1;
    
    float local_max = -1e38f;
    int local_idx = 0;
    
    for (int d1 = start; d1 < end; d1++) {
        float val = base[(int64_t)d1 * dim2];
        if (val > local_max) {
            local_max = val;
            local_idx = d1;
        }
    }
    
    // Warp reduction to find global max
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, local_max, offset);
        int other_idx = __shfl_down_sync(0xffffffff, local_idx, offset);
        if (other_val > local_max) {
            local_max = other_val;
            local_idx = other_idx;
        }
    }
    
    if (lane == 0) {
        output[warp_id] = (int64_t)local_idx;
    }
}

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
) {
    int total = batch_size * dim2;
    // 4 warps per block = 128 threads
    int warps_per_block = 4;
    int threads_per_block = warps_per_block * 32;
    int grid_size = (total + warps_per_block - 1) / warps_per_block;
    
    argmax_dim1_warp_kernel<<<grid_size, threads_per_block, 0, stream>>>(
        input, output, batch_size, dim1, dim2
    );
}
