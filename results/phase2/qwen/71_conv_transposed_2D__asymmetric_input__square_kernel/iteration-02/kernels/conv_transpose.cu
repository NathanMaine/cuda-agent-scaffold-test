#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Custom kernel for 3x3 transposed convolution, stride 1, padding 0
// Input: NCHW, Output: NCHW
// For each output pixel (oh, ow), we sum over input pixels and kernel positions
// out[n, oc, oh, ow] = sum_ic sum_kh sum_kw input[n, ic, oh - kh, ow - kw] * weight[oc, ic, kh, kw]
// where oh - kh is in [0, H_in) and ow - kw is in [0, W_in)

// For 3x3 kernel, stride 1, padding 0:
// H_out = H_in + 2, W_out = W_in + 2
// out[n, oc, oh, ow] = sum_ic sum_kh sum_kw input[n, ic, oh - kh, ow - kw] * weight[oc, ic, kh, kw]
// kh, kw in {0, 1, 2}
// input index: ih = oh - kh, iw = ow - kw
// valid if 0 <= ih < H_in and 0 <= iw < W_in

template<int BLOCK_SIZE>
__global__ void conv_transpose_3x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    // Each thread computes one output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    
    if (idx >= total) return;
    
    // Decode indices
    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);
    
    float sum = 0.0f;
    
    // Loop over input channels and kernel positions
    for (int ic = 0; ic < C_in; ic++) {
        for (int kh = 0; kh < 3; kh++) {
            int ih = h - kh;
            if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < 3; kw++) {
                int iw = w - kw;
                if (iw < 0 || iw >= W_in) continue;
                
                float in_val = input[((n * C_in + ic) * H_in + ih) * W_in + iw];
                float w_val = weight[((c_out * C_in + ic) * 3 + kh) * 3 + kw];
                sum += in_val * w_val;
            }
        }
    }
    
    output[idx] = sum;
}

// Optimized version with shared memory for weight
__global__ void conv_transpose_3x3_optimized(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    // Each block handles a tile of output for one (n, c_out) pair
    // Block size: 32x8 = 256 threads
    // Each thread computes one output pixel
    
    extern __shared__ float smem_weight[];
    
    int tid = threadIdx.x;
    int block_id = blockIdx.x;
    
    // Grid: (N * C_out * H_out_tiles, W_out_tiles)
    // Let's use a simpler approach: each thread does one output element
    // but with better memory access patterns
    
    int idx = block_id * 256 + tid;
    int total = N * C_out * H_out * W_out;
    
    if (idx >= total) return;
    
    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);
    
    float sum = 0.0f;
    
    // Unroll the 3x3 kernel
    for (int ic = 0; ic < C_in; ic++) {
        // Load input values for this ic
        // ih = h - kh, iw = w - kw
        
        // kh=0, kw=0: ih=h, iw=w
        if (h < H_in && w < W_in) {
            sum += input[((n * C_in + ic) * H_in + h) * W_in + w] * weight[((c_out * C_in + ic) * 3 + 0) * 3 + 0];
        }
        // kh=0, kw=1: ih=h, iw=w-1
        if (h < H_in && w - 1 >= 0 && w - 1 < W_in) {
            sum += input[((n * C_in + ic) * H_in + h) * W_in + (w - 1)] * weight[((c_out * C_in + ic) * 3 + 0) * 3 + 1];
        }
        // kh=0, kw=2: ih=h, iw=w-2
        if (h < H_in && w - 2 >= 0 && w - 2 < W_in) {
            sum += input[((n * C_in + ic) * H_in + h) * W_in + (w - 2)] * weight[((c_out * C_in + ic) * 3 + 0) * 3 + 2];
        }
        // kh=1, kw=0: ih=h-1, iw=w
        if (h - 1 >= 0 && h - 1 < H_in && w < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 1)) * W_in + w] * weight[((c_out * C_in + ic) * 3 + 1) * 3 + 0];
        }
        // kh=1, kw=1: ih=h-1, iw=w-1
        if (h - 1 >= 0 && h - 1 < H_in && w - 1 >= 0 && w - 1 < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 1)) * W_in + (w - 1)] * weight[((c_out * C_in + ic) * 3 + 1) * 3 + 1];
        }
        // kh=1, kw=2: ih=h-1, iw=w-2
        if (h - 1 >= 0 && h - 1 < H_in && w - 2 >= 0 && w - 2 < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 1)) * W_in + (w - 2)] * weight[((c_out * C_in + ic) * 3 + 1) * 3 + 2];
        }
        // kh=2, kw=0: ih=h-2, iw=w
        if (h - 2 >= 0 && h - 2 < H_in && w < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 2)) * W_in + w] * weight[((c_out * C_in + ic) * 3 + 2) * 3 + 0];
        }
        // kh=2, kw=1: ih=h-2, iw=w-1
        if (h - 2 >= 0 && h - 2 < H_in && w - 1 >= 0 && w - 1 < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 2)) * W_in + (w - 1)] * weight[((c_out * C_in + ic) * 3 + 2) * 3 + 1];
        }
        // kh=2, kw=2: ih=h-2, iw=w-2
        if (h - 2 >= 0 && h - 2 < H_in && w - 2 >= 0 && w - 2 < W_in) {
            sum += input[((n * C_in + ic) * H_in + (h - 2)) * W_in + (w - 2)] * weight[((c_out * C_in + ic) * 3 + 2) * 3 + 2];
        }
    }
    
    output[idx] = sum;
}

// Even more optimized: use float4 for vectorized loads
__global__ void conv_transpose_3x3_vectorized(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    // Each thread computes 4 consecutive output elements in width
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int total4 = N * C_out * H_out * (W_out / 4);
    
    if (idx4 >= total4) return;
    
    int w4 = idx4 % (W_out / 4);
    int h = (idx4 / (W_out / 4)) % H_out;
    int c_out = (idx4 / ((W_out / 4) * H_out)) % C_out;
    int n = idx4 / ((W_out / 4) * H_out * C_out);
    
    int w_base = w4 * 4;
    
    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    
    for (int ic = 0; ic < C_in; ic++) {
        for (int kh = 0; kh < 3; kh++) {
            int ih = h - kh;
            if (ih < 0 || ih >= H_in) continue;
            
            for (int kw = 0; kw < 3; kw++) {
                for (int dw = 0; dw < 4; dw++) {
                    int iw = w_base + dw - kw;
                    if (iw >= 0 && iw < W_in) {
                        float in_val = input[((n * C_in + ic) * H_in + ih) * W_in + iw];
                        float w_val = weight[((c_out * C_in + ic) * 3 + kh) * 3 + kw];
                        sums[dw] += in_val * w_val;
                    }
                }
            }
        }
    }
    
    // Write back
    int out_base = ((n * C_out + c_out) * H_out + h) * W_out + w_base;
    for (int dw = 0; dw < 4; dw++) {
        if (w_base + dw < W_out) {
            output[out_base + dw] = sums[dw];
        }
    }
}

extern "C" void conv_transpose_launcher(
    float* output,
    const float* input,
    const float* weight,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out,
    int config,
    cudaStream_t stream
) {
    int total = N * C_out * H_out * W_out;
    
    switch(config) {
        case 0: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_kernel<256><<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        case 1: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_optimized<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        case 2: {
            int total4 = N * C_out * H_out * (W_out / 4);
            int blocks = (total4 + 255) / 256;
            conv_transpose_3x3_vectorized<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        default: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_kernel<256><<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
    }
}
