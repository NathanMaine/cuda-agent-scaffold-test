#include <cuda_runtime.h>

// Transposed 2D convolution kernel
// For each output element (n, c_out, h_out, w_out):
//   sum over c_in, kh, kw where (h_out + padding - kh*dilation) % stride == 0
//   and the resulting h_in, w_in are in bounds
__global__ void conv_transpose2d_kernel(
    const float* __restrict__ input,   // (N, C_in, H_in, W_in)
    const float* __restrict__ weight,  // (C_in, C_out, K, K)
    float* __restrict__ output,        // (N, C_out, H_out, W_out)
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C_out * H_out * W_out;
    if (idx >= total) return;

    int w_out = idx % W_out;
    int tmp = idx / W_out;
    int h_out = tmp % H_out;
    tmp = tmp / H_out;
    int c_out = tmp % C_out;
    int n = tmp / C_out;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in; c_in++) {
        for (int kh = 0; kh < K; kh++) {
            int h_val = h_out + padding - kh * dilation;
            if (h_val < 0 || h_val % stride != 0) continue;
            int h_in = h_val / stride;
            if (h_in >= H_in) continue;

            for (int kw = 0; kw < K; kw++) {
                int w_val = w_out + padding - kw * dilation;
                if (w_val < 0 || w_val % stride != 0) continue;
                int w_in = w_val / stride;
                if (w_in >= W_in) continue;

                float in_val = input[((n * C_in + c_in) * H_in + h_in) * W_in + w_in];
                float w_val_f = weight[((c_in * C_out + c_out) * K + kh) * K + kw];
                sum += in_val * w_val_f;
            }
        }
    }

    output[idx] = sum;
}

extern "C" void conv_transpose2d_forward(
    float* output,
    const float* input,
    const float* weight,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation,
    cudaStream_t stream
) {
    int total = N * C_out * H_out * W_out;
    int block = 256;
    int grid = (total + block - 1) / block;

    conv_transpose2d_kernel<<<grid, block, 0, stream>>>(
        input, weight, output,
        N, C_in, C_out,
        H_in, W_in, H_out, W_out,
        K, stride, padding, dilation
    );
}
