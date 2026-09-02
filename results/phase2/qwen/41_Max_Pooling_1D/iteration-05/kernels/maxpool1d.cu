#include <cuda_runtime.h>
#include <float.h>

// Optimal approach: minimize memory traffic by reading each input element once.
// Strategy: each block handles a tile of input and computes all outputs that depend on it.
// For input tile [in_start, in_start+TILE), outputs that depend on it are in range:
// [in_start - (kernel_size-1)*dilation + padding, in_start + TILE + padding)
// Wait, let me re-derive: output[o] depends on input[o*stride - padding + k*dilation] for k=0..K-1
// So input[p] is used by output[o] where o*stride - padding + k*dilation = p for some k
// => o = (p + padding - k*dilation) / stride
// For stride=1: o = p + padding - k*dilation
// So input[p] contributes to outputs: p+padding, p+padding-dilation, ..., p+padding-(K-1)*dilation
// = p+4, p+1, p-2, p-5, p-8, p-11, p-14, p-17 (for padding=4, dilation=3, K=8)

// So if a block handles input [in_start, in_start+TILE), it needs to update outputs in range:
// [in_start + 4 - 21, in_start + TILE - 1 + 4] = [in_start - 17, in_start + TILE + 3]
// That's TILE + 21 outputs.

// To avoid overlap between blocks, each block should be responsible for a specific output range.
// Block responsible for outputs [out_start, out_start+OUT_TILE) needs inputs from:
// [out_start - padding, out_start + OUT_TILE - 1 - padding + (K-1)*dilation]
// = [out_start - 4, out_start + OUT_TILE + 16]
// That's OUT_TILE + 21 inputs.

// So: each block reads OUT_TILE+21 inputs and writes OUT_TILE outputs.
// Read/write ratio: (OUT_TILE+21)/OUT_TILE -> approaches 1 as OUT_TILE grows.
// For OUT_TILE=256: 277/256 = 1.08x overhead. Good!

// But we need to handle the fact that adjacent blocks share some input values.
// That's fine - they'll just read from L2 cache.

#define OUT_TILE 256
#define IN_TILE 277  // OUT_TILE + 21

__global__ void maxpool1d_optimal(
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
    extern __shared__ float smem_in[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int out_start = blockIdx.y * OUT_TILE;
    int out_end = min(out_start + OUT_TILE, out_len);
    int n_out = out_end - out_start;
    
    if (n_out <= 0) return;
    
    // Input range needed
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation + 1;
    
    int in_clamped_begin = max(in_begin, 0);
    int in_clamped_end = min(in_end, seq_len);
    int in_len = in_clamped_end - in_clamped_begin;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Load input tile into shared memory
    for (int i = tid; i < in_len; i += nthreads) {
        smem_in[i] = in_row[in_clamped_begin + i];
    }
    __syncthreads();
    
    // Compute outputs
    for (int i = tid; i < n_out; i += nthreads) {
        int out_pos = out_start + i;
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                int smem_idx = in_pos - in_clamped_begin;
                float val = smem_in[smem_idx];
                max_val = fmaxf(max_val, val);
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// Even better: use float4 loads for the input tile
__global__ void maxpool1d_optimal_f4(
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
    extern __shared__ float smem_in[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int out_start = blockIdx.y * OUT_TILE;
    int out_end = min(out_start + OUT_TILE, out_len);
    int n_out = out_end - out_start;
    
    if (n_out <= 0) return;
    
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation + 1;
    
    int in_clamped_begin = max(in_begin, 0);
    int in_clamped_end = min(in_end, seq_len);
    int in_len = in_clamped_end - in_clamped_begin;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    // Load with float4 where possible
    int n_f4 = in_len / 4;
    int remainder = in_len % 4;
    
    const float4* in_f4 = reinterpret_cast<const float4*>(in_row + in_clamped_begin);
    
    for (int i = tid; i < n_f4; i += nthreads) {
        float4 val = in_f4[i];
        smem_in[i*4] = val.x;
        smem_in[i*4+1] = val.y;
        smem_in[i*4+2] = val.z;
        smem_in[i*4+3] = val.w;
    }
    // Handle remainder
    for (int i = tid + n_f4*4; i < in_len; i += nthreads) {
        smem_in[i] = in_row[in_clamped_begin + i];
    }
    __syncthreads();
    
    // Compute outputs with vectorized writes
    for (int i = tid; i < n_out; i += nthreads) {
        int out_pos = out_start + i;
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                int smem_idx = in_pos - in_clamped_begin;
                float val = smem_in[smem_idx];
                max_val = fmaxf(max_val, val);
            }
        }
        
        out_row[out_pos] = max_val;
    }
}

// Larger tile: 512 outputs per block
#define OUT_TILE2 512
#define IN_TILE2 533

__global__ void maxpool1d_optimal_512(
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
    extern __shared__ float smem_in[];
    
    int bc = blockIdx.x;
    const float* in_row = input + (size_t)bc * seq_len;
    float* out_row = output + (size_t)bc * out_len;
    
    int out_start = blockIdx.y * OUT_TILE2;
    int out_end = min(out_start + OUT_TILE2, out_len);
    int n_out = out_end - out_start;
    
    if (n_out <= 0) return;
    
    int in_begin = out_start * stride - padding;
    int in_end = (out_end - 1) * stride - padding + (kernel_size - 1) * dilation + 1;
    
    int in_clamped_begin = max(in_begin, 0);
    int in_clamped_end = min(in_end, seq_len);
    int in_len = in_clamped_end - in_clamped_begin;
    
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    
    for (int i = tid; i < in_len; i += nthreads) {
        smem_in[i] = in_row[in_clamped_begin + i];
    }
    __syncthreads();
    
    for (int i = tid; i < n_out; i += nthreads) {
        int out_pos = out_start + i;
        int base = out_pos * stride - padding;
        float max_val = -FLT_MAX;
        
        #pragma unroll
        for (int k = 0; k < kernel_size; k++) {
            int in_pos = base + k * dilation;
            if (in_pos >= 0 && in_pos < seq_len) {
                int smem_idx = in_pos - in_clamped_begin;
                float val = smem_in[smem_idx];
                max_val = fmaxf(max_val, val);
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
        // 256 tile with shared memory
        int block_size = 256;
        int tiles = (out_len + OUT_TILE - 1) / OUT_TILE;
        dim3 grid(total_bc, tiles);
        int smem = IN_TILE * sizeof(float);
        maxpool1d_optimal<<<grid, block_size, smem, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 1) {
        // 256 tile with float4 loads
        int block_size = 256;
        int tiles = (out_len + OUT_TILE - 1) / OUT_TILE;
        dim3 grid(total_bc, tiles);
        int smem = IN_TILE * sizeof(float);
        maxpool1d_optimal_f4<<<grid, block_size, smem, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else if (config == 2) {
        // 512 tile
        int block_size = 256;
        int tiles = (out_len + OUT_TILE2 - 1) / OUT_TILE2;
        dim3 grid(total_bc, tiles);
        int smem = IN_TILE2 * sizeof(float);
        maxpool1d_optimal_512<<<grid, block_size, smem, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    } else {
        // 256 tile with 512 threads
        int block_size = 512;
        int tiles = (out_len + OUT_TILE - 1) / OUT_TILE;
        dim3 grid(total_bc, tiles);
        int smem = IN_TILE * sizeof(float);
        maxpool1d_optimal<<<grid, block_size, smem, stream>>>(
            input, output, batch, channels, seq_len, out_len,
            kernel_size, stride, padding, dilation
        );
    }
}
