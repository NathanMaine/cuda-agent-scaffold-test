#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Custom kernel for 3x3 transposed convolution, stride 1, padding 0
// Input: NCHW, Output: NCHW
// Transposed conv: out[n, oc, oh, ow] = sum_ic sum_kh sum_kw input[n, ic, ih, iw] * weight[oc, ic, kh, kw]
// where ih = oh - kh, iw = ow - kw (for stride=1, padding=0)
// Valid if 0 <= ih < H_in and 0 <= iw < W_in
// H_out = H_in + 2, W_out = W_in + 2

__global__ void conv_transpose_3x3_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    
    if (idx >= total) return;
    
    // Decode indices: output is NCHW
    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);
    
    float sum = 0.0f;
    
    // For each input channel
    for (int ic = 0; ic < C_in; ic++) {
        // For each kernel position (kh, kw)
        for (int kh = 0; kh < 3; kh++) {
            int ih = h - kh;
            if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < 3; kw++) {
                int iw = w - kw;
                if (iw < 0 || iw >= W_in) continue;
                
                // Input index: ((n * C_in + ic) * H_in + ih) * W_in + iw
                float in_val = input[((n * C_in + ic) * H_in + ih) * W_in + iw];
                // Weight index: ((c_out * C_in + ic) * 3 + kh) * 3 + kw
                float w_val = weight[((c_out * C_in + ic) * 3 + kh) * 3 + kw];
                sum += in_val * w_val;
            }
        }
    }
    
    output[idx] = sum;
}

// Optimized: precompute weight pointers and use better memory access
__global__ void conv_transpose_3x3_optimized(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    
    if (idx >= total) return;
    
    int w = idx % W_out;
    int h = (idx / W_out) % H_out;
    int c_out = (idx / (W_out * H_out)) % C_out;
    int n = idx / (W_out * H_out * C_out);
    
    float sum = 0.0f;
    
    // Precompute base pointers
    const float* in_base = input + (n * C_in) * H_in * W_in;
    const float* w_base = weight + c_out * C_in * 9;
    
    for (int ic = 0; ic < C_in; ic++) {
        const float* in_ch = in_base + ic * H_in * W_in;
        const float* w_ch = w_base + ic * 9;
        
        // Unroll 3x3 kernel
        // kh=0: ih = h
        if (h < H_in) {
            const float* in_row0 = in_ch + h * W_in;
            if (w < W_in) sum += in_row0[w] * w_ch[0];
            if (w - 1 >= 0 && w - 1 < W_in) sum += in_row0[w-1] * w_ch[1];
            if (w - 2 >= 0 && w - 2 < W_in) sum += in_row0[w-2] * w_ch[2];
        }
        // kh=1: ih = h-1
        if (h - 1 >= 0 && h - 1 < H_in) {
            const float* in_row1 = in_ch + (h-1) * W_in;
            if (w < W_in) sum += in_row1[w] * w_ch[3];
            if (w - 1 >= 0 && w - 1 < W_in) sum += in_row1[w-1] * w_ch[4];
            if (w - 2 >= 0 && w - 2 < W_in) sum += in_row1[w-2] * w_ch[5];
        }
        // kh=2: ih = h-2
        if (h - 2 >= 0 && h - 2 < H_in) {
            const float* in_row2 = in_ch + (h-2) * W_in;
            if (w < W_in) sum += in_row2[w] * w_ch[6];
            if (w - 1 >= 0 && w - 1 < W_in) sum += in_row2[w-1] * w_ch[7];
            if (w - 2 >= 0 && w - 2 < W_in) sum += in_row2[w-2] * w_ch[8];
        }
    }
    
    output[idx] = sum;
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
            conv_transpose_3x3_kernel<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        case 1: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_optimized<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        default: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_optimized<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
    }
}
