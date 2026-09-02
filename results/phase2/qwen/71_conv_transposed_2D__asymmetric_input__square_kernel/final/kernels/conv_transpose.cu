#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Transposed convolution 3x3, stride 1, padding 0
// Using the adjoint relationship: transposed conv with kernel w = conv with flipped kernel w'
// w'[kh][kw] = w[2-kh][2-kw]
// out[oh,ow] = sum_ic sum_kh sum_kw in[oh-kh, ow-kw] * w'[kh,kw]
//            = sum_ic sum_kh sum_kw in[oh-kh, ow-kw] * w[2-kh, 2-kw]

__global__ void conv_transpose_3x3_gather_flipped(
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
                // Use flipped weight: w[2-kh, 2-kw]
                float w_val = weight[((c_out * C_in + ic) * 3 + (2-kh)) * 3 + (2-kw)];
                sum += in_val * w_val;
            }
        }
    }
    
    output[idx] = sum;
}

// Also try: out[oh,ow] = sum in[ih,iw] * w[kh,kw] where ih = oh - (2-kh), iw = ow - (2-kw)
// i.e., ih = oh - 2 + kh, iw = ow - 2 + kw
__global__ void conv_transpose_3x3_gather_v2(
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
    int blocks = (total + 255) / 256;
    
    switch(config) {
        case 0: {
            conv_transpose_3x3_gather_flipped<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        case 1: {
            conv_transpose_3x3_gather_v2<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
        default: {
            conv_transpose_3x3_gather_flipped<<<blocks, 256, 0, stream>>>(
                input, weight, output, N, C_in, C_out, H_in, W_in, H_out, W_out);
            break;
        }
    }
}
