#include <cuda_runtime.h>
#include <climits>

// Coalesced argmax: each block handles one (batch, row), threads read consecutive cols
// Uses packed 64-bit atomicMax for correct tie-breaking
// Pack: upper 32 = sortable float bits, lower 32 = (INT_MAX - row) so larger = smaller row

__device__ __forceinline__ int float_to_sortable(float f) {
    int bits = __float_as_int(f);
    // Make sortable: positive floats have sign bit 0, negative have sign bit 1
    // We want: larger float -> larger sortable int
    // For positive: flip sign bit (0->1) so they sort after negatives
    // For negative: flip all bits so more negative -> smaller
    if (bits < 0) {
        return ~bits;
    } else {
        return bits ^ 0x80000000;
    }
}

__device__ __forceinline__ float sortable_to_float(int s) {
    int bits;
    if (s < 0) {
        bits = ~s;
    } else {
        bits = s ^ 0x80000000;
    }
    return __int_as_float(bits);
}

#define BLOCK_SIZE 256

__global__ void argmax_coalesced_kernel(
    unsigned long long* results,  // [batch * dim2] packed (sortable_val, neg_row)
    const float* input,
    int batch,
    int dim1,
    int dim2
) {
    int row = blockIdx.x;
    int batch_idx = blockIdx.y;
    
    if (row >= dim1 || batch_idx >= batch) return;
    
    int tid = threadIdx.x;
    const float* row_ptr = input + ((size_t)batch_idx * dim1 + row) * dim2;
    
    for (int c = tid; c < dim2; c += BLOCK_SIZE) {
        float val = row_ptr[c];
        int sortable = float_to_sortable(val);
        int neg_row = INT_MAX - row;  // larger = smaller row index
        
        unsigned long long packed = ((unsigned long long)(unsigned int)sortable << 32) | (unsigned int)neg_row;
        size_t idx = (size_t)batch_idx * dim2 + c;
        
        // atomicMax on unsigned long long
        atomicMax(&results[idx], packed);
    }
}

__global__ void finalize_kernel(
    int64_t* output,
    const unsigned long long* results,
    int total
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < total) {
        unsigned long long packed = results[tid];
        int neg_row = (int)(packed & 0xFFFFFFFF);
        int row = INT_MAX - neg_row;
        output[tid] = (int64_t)row;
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
    int total = batch * dim2;
    
    // Allocate temp buffer for packed results
    unsigned long long* results;
    cudaMalloc(&results, total * sizeof(unsigned long long));
    
    // Initialize to 0 (which represents -inf value and row=INT_MAX)
    // Actually 0 in sortable = most negative float, and neg_row=0 means row=INT_MAX
    // We want initial state to be "no value seen", so use 0 which is the smallest
    cudaMemsetAsync(results, 0, total * sizeof(unsigned long long), stream);
    
    // Main coalesced kernel
    dim3 grid(dim1, batch);
    argmax_coalesced_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        results, input, batch, dim1, dim2);
    
    // Finalize: extract row indices
    int blocks = (total + 255) / 256;
    finalize_kernel<<<blocks, 256, 0, stream>>>(output, results, total);
    
    cudaFree(results);
}
