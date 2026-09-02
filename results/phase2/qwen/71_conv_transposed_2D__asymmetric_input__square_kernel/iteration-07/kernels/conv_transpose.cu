#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Transposed convolution using scatter approach
// For each input pixel (n, ic, ih, iw) and each kernel position (kh, kw):
//   output[n, oc, ih + kh, iw + kw] += input[n, ic, ih, iw] * weight[oc, ic, kh, kw]
// This requires atomicAdd for floating point

__global__ void conv_transpose_3x3_scatter(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out
) {
    // Zero out output first (or assume it's zeroed)
    // Each thread handles one input pixel and one output channel
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_in = N * C_in * H_in * W_in;
    
    if (idx >= total_in) return;
    
    int w = idx % W_in;
    int h = (idx / W_in) % H_in;
    int ic = (idx / (W_in * H_in)) % C_in;
    int n = idx / (W_in * H_in * C_in);
    
    float in_val = input[idx];
    
    for (int oc = 0; oc < C_out; oc++) {
        for (int kh = 0; kh < 3; kh++) {
            int oh = h + kh;
            if (oh >= H_out) continue;
            for (int kw = 0; kw < 3; kw++) {
                int ow = w + kw;
                if (ow >= W_out) continue;
                
                float w_val = weight[((oc * C_in + ic) * 3 + kh) * 3 + kw];
                float contrib = in_val * w_val;
                
                int out_idx = ((n * C_out + oc) * H_out + oh) * W_out + ow;
                atomicAdd(&output[out_idx], contrib);
            }
        }
    }
}

// Gather approach: for each output pixel, gather from input
// out[n, oc, oh, ow] = sum_ic sum_kh sum_kw input[n, ic, oh-kh, ow-kw] * weight[oc, ic, kh, kw]
// where 0 <= oh-kh < H_in and 0 <= ow-kw < W_in

__global__ void conv_transpose_3x3_gather(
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

extern "C" void conv_transpose_launcher(
    float* output,
    const float* input,
    const float* weight,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out,
    int config,
    cudaStream_t stream
) {
    switch(config) {
        case 0: {
            // Zero output first
            cudaMemsetAsync(output, 0, N * C_out * H_out * W_out * sizeof(float), stream);
            int total_in = N * C_in * H_in * W_in;
            int blocks = (total_in + 255) / 256;
            conv_transpose_3x3_scatter<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        case 1: {
            int total = N * C_out * H_out * W_out;
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_gather<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        default: {
            int total = N * C_out * H_out * W_out;
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_gather<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
    }
}
