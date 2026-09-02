#include <cuda_runtime.h>

__global__ void conv_transpose2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int wo = idx % W_out;
    int ho = (idx / W_out) % H_out;
    int co = (idx / (W_out * H_out)) % C_out;
    int n  = idx / (W_out * H_out * C_out);

    float sum = 0.0f;

    for (int ci = 0; ci < C_in; ci++) {
        for (int kh = 0; kh < K; kh++) {
            for (int kw = 0; kw < K; kw++) {
                // In transposed conv: output position ho corresponds to input position ih
                // if ho = ih * stride - padding + kh * dilation
                // So: ih = (ho + padding - kh * dilation) / stride
                int rem_h = ho + padding - kh * dilation;
                int rem_w = wo + padding - kw * dilation;
                if (rem_h < 0 || rem_w < 0) continue;
                if (rem_h % stride != 0 || rem_w % stride != 0) continue;
                int ih = rem_h / stride;
                int iw = rem_w / stride;
                if (ih < 0 || ih >= H_in || iw < 0 || iw >= W_in) continue;
                float in_val = input[((n * C_in + ci) * H_in + ih) * W_in + iw];
                float w_val = weight[((ci * C_out + co) * K + kh) * K + kw];
                sum += in_val * w_val;
            }
        }
    }

    output[((n * C_out + co) * H_out + ho) * W_out + wo] = sum;
}

extern "C" void conv_transpose2d_launcher(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation,
    cudaStream_t stream
) {
    int total = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    conv_transpose2d_kernel<<<grid_size, block_size, 0, stream>>>(
        input, weight, output,
        N, C_in, C_out, H_in, W_in, H_out, W_out,
        K, stride, padding, dilation
    );
}
