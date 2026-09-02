#include <cuda_runtime.h>
#include <float.h>

// Each block handles a segment of one (batch, channel) row.
// We load a window of input into shared memory and compute outputs.
// With kernel_size=8, dilation=3, the window span is 3*(8-1)=21 elements.
// For stride=1, output[i] depends on input[i-4] to input[i+17].
// So we need a sliding window of 21+1=22 input elements per output.

// Strategy: each thread computes multiple consecutive outputs, reusing input values.
// We use shared memory to hold a window of input values.

#define WINDOW_SIZE 22  // max span of input needed for one output + 1

__global__ void maxpool1d_sliding(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    // Each block handles one (batch, channel) pair
    int bc = blockIdx.x;
    int b = bc / channels;
    int c = bc % channels;
    
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Each thread handles multiple output positions
    for (int out_pos = tid; out_pos < out_len; out_pos += nthreads) {
        int in_start = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = in_start + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                float val = in_row[in_pos];
                if (val > max_val) max_val = val;
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// Optimized: process multiple outputs per thread with shared memory window
// For stride=1, dilation=3, kernel=8: output[i] = max of input at positions
// i-4, i-1, i+2, i+5, i+8, i+11, i+14, i+17
// Consecutive outputs share many input positions.

__global__ void maxpool1d_optimized(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Each thread processes a chunk of consecutive outputs
    // Use register-level reuse: load input values once, use for multiple outputs
    int outputs_per_thread = (out_len + nthreads - 1) / nthreads;
    int start = tid * outputs_per_thread;
    int end = min(start + outputs_per_thread, out_len);
    
    if (start >= out_len) return;
    
    // For each output, we need input positions: out_pos*stride - padding + k*dilation
    // With stride=1, padding=4, dilation=3, kernel=8:
    // positions: out_pos-4, out_pos-1, out_pos+2, out_pos+5, out_pos+8, out_pos+11, out_pos+14, out_pos+17
    
    // Load the first needed input value
    int first_in = start * stride - padding;
    int last_in = (end - 1) * stride - padding + (kernel_size - 1) * dilation;
    
    // We'll just do the straightforward approach but with better memory access patterns
    for (int out_pos = start; out_pos < end; out_pos++) {
        int in_start = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = in_start + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                float val = in_row[in_pos];
                if (val > max_val) max_val = val;
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// Best approach: shared memory tiling
// Each block loads a tile of input into shared memory, computes outputs
// Tile size: enough to cover the window for all outputs in the block

#define TILE_OUT 256  // outputs per block
#define TILE_IN 280    // input elements needed (TILE_OUT + window_span)

__global__ void maxpool1d_tiled(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    extern __shared__ float smem[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int out_start = blockIdx.y * TILE_OUT;
    int out_end = min(out_start + TILE_OUT, out_len);
    int n_out = out_end - out_start;
    
    if (n_out <= 0) return;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Input range needed: from (out_start*stride - padding) to ((out_end-1)*stride - padding + (kernel_size-1)*dilation)
    int in_start = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation + 1;
    
    int in_clamped_start = max(in_start, 0);
    int in_clamped_end = min(in_end, seq_len);
    int in_len = in_clamped_end - in_clamped_start;
    
    // Load input tile into shared memory
    for (int i = tid; i < in_len; i += nthreads) {
        smem[i] = in_row[in_clamped_start + i];
    }
    __syncthreads();
    
    // Compute outputs
    for (int i = tid; i < n_out; i += nthreads) {
        int out_pos = out_start + i;
        int base_in = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base_in + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                int smem_idx = in_pos - in_clamped_start;
                float val = smem[smem_idx];
                if (val > max_val) max_val = val;
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

extern "C" void maxpool1d_launcher(
    float* output,
    const float* input,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int config,
    cudaStream_t stream
) {
    int total_bc = batch * channels;
    
    if (config == 0) {
        // Simple: one block per (batch, channel)
        int block_size = 256;
        maxpool1d_sliding<<<total_bc, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // Tiled with shared memory
        int block_size = 256;
        int tiles_per_row = (out_len + TILE_OUT - 1) / TILE_OUT;
        dim3 grid(total_bc, tiles_per_row);
        int smem_size = TILE_IN * sizeof(float);
        maxpool1d_tiled<<<grid, block_size, smem_size, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else {
        // Optimized per-thread chunking
        int block_size = 256;
        maxpool1d_optimized<<<total_bc, block_size, 0, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
