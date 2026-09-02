#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Transposed convolution 3x3, stride 1, padding 0
// out[n, oc, oh, ow] = sum_ic sum_kh sum_kw input[n, ic, ih, iw] * weight[oc, ic, kh, kw]
// where ih = oh - kh, iw = ow - kw
// For this to be valid: 0 <= ih < H_in, 0 <= iw < W_in
// H_out = H_in + 2, W_out = W_in + 2

// Alternative: think of it as regular conv with flipped kernel
// out[oh, ow] = sum in[ih, iw] * w[2-kh, 2-kw] where ih = oh - (2-kh) = oh - 2 + kh
// Let's just use the direct formula but double check with a small example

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

// Try with flipped kernel: w_flipped[kh][kw] = w[2-kh][2-kw]
// out[oh, ow] = sum in[ih, iw] * w_flipped[kh, kw] where ih = oh - kh, iw = ow - kw
// = sum in[oh-kh, ow-kw] * w[2-kh, 2-kw]
// Let kh' = 2-kh, kw' = 2-kw
// = sum in[oh-2+kh', ow-2+kw'] * w[kh', kw']
// So ih = oh - 2 + kh', iw = ow - 2 + kw'

__global__ void conv_transpose_3x3_flipped(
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
            int ih = h - 2 + kh;
            if (ih < 0 || ih >= H_in) continue;
            for (int kw = 0; kw < 3; kw++) {
                int iw = w - 2 + kw;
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
            conv_transpose_3x3_flipped<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        default: {
            int blocks = (total + 255) / 256;
            conv_transpose_3x3_flipped<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
    }
}
