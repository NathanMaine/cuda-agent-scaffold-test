#include <cuda_runtime.h>

__global__ void conv_transpose2d_k3_s1(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int padding, int groups
) {
    // TILE: 32 wide x 8 tall output elements per block
    // Shared memory: (8+2) x (32+2) = 10 x 34 = 340 floats per input channel iteration
    __shared__ float s_input[10 * 34];

    const int TILE_W = 32;
    const int TILE_H = 8;
    const int K = 3;
    const int PAD_W = 34;  // TILE_W + K - 1
    const int PAD_H = 10;  // TILE_H + K - 1

    int ow_base = blockIdx.x * TILE_W;
    int oh_base = blockIdx.y * TILE_H;
    int boc = blockIdx.z;
    int n = boc / out_channels;
    int oc = boc % out_channels;

    int group_out = out_channels / groups;
    int group_in = in_channels / groups;
    int g = oc / group_out;
    int oc_local = oc % group_out;
    int ic_start = g * group_in;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * TILE_W + tx;

    int oh = oh_base + ty;
    int ow = ow_base + tx;

    float sum = 0.0f;

    for (int ic = ic_start; ic < ic_start + group_in; ic++) {
        int ih_base = oh_base + padding - 2;
        int iw_base = ow_base + padding - 2;

        // Load input tile cooperatively (340 elements, 256 threads)
        for (int idx = tid; idx < PAD_H * PAD_W; idx += TILE_W * TILE_H) {
            int sh = idx / PAD_W;
            int sw = idx % PAD_W;
            int ih = ih_base + sh;
            int iw = iw_base + sw;
            float val = 0.0f;
            if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
                val = input[((n * in_channels + ic) * H_in + ih) * W_in + iw];
            }
            s_input[sh * PAD_W + sw] = val;
        }
        __syncthreads();

        if (oh < H_out && ow < W_out) {
            int w_off = (ic * group_out + oc_local) * 9;
            float w0 = weight[w_off + 0];
            float w1 = weight[w_off + 1];
            float w2 = weight[w_off + 2];
            float w3 = weight[w_off + 3];
            float w4 = weight[w_off + 4];
            float w5 = weight[w_off + 5];
            float w6 = weight[w_off + 6];
            float w7 = weight[w_off + 7];
            float w8 = weight[w_off + 8];

            // kh=0: sh = ty+2, kh=1: sh = ty+1, kh=2: sh = ty
            // kw=0: sw = tx+2, kw=1: sw = tx+1, kw=2: sw = tx
            int base0 = (ty + 2) * PAD_W;
            int base1 = (ty + 1) * PAD_W;
            int base2 = ty * PAD_W;

            sum += s_input[base0 + tx + 2] * w0;
            sum += s_input[base0 + tx + 1] * w1;
            sum += s_input[base0 + tx    ] * w2;
            sum += s_input[base1 + tx + 2] * w3;
            sum += s_input[base1 + tx + 1] * w4;
            sum += s_input[base1 + tx    ] * w5;
            sum += s_input[base2 + tx + 2] * w6;
            sum += s_input[base2 + tx + 1] * w7;
            sum += s_input[base2 + tx    ] * w8;
        }
        __syncthreads();
    }

    if (oh < H_out && ow < W_out) {
        output[((n * out_channels + oc) * H_out + oh) * W_out + ow] = sum;
    }
}

// General kernel for non-3x3 or non-stride-1 cases
__global__ void conv_transpose2d_general(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int batch_size, int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int kernel_size, int stride, int padding, int groups
) {
    int total = batch_size * out_channels * H_out * W_out;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        int ow = i % W_out;
        int tmp = i / W_out;
        int oh = tmp % H_out;
        tmp /= H_out;
        int oc = tmp % out_channels;
        int n = tmp / out_channels;

        int group_out = out_channels / groups;
        int group_in = in_channels / groups;
        int g = oc / group_out;
        int oc_local = oc % group_out;
        int ic_start = g * group_in;

        float sum = 0.0f;
        for (int ic = ic_start; ic < ic_start + group_in; ic++) {
            for (int kh = 0; kh < kernel_size; kh++) {
                int ih_s = oh + padding - kh;
                if (ih_s < 0 || ih_s % stride != 0) continue;
                int ih = ih_s / stride;
                if (ih >= H_in) continue;
                for (int kw = 0; kw < kernel_size; kw++) {
                    int iw_s = ow + padding - kw;
                    if (iw_s < 0 || iw_s % stride != 0) continue;
                    int iw = iw_s / stride;
                    if (iw >= W_in) continue;
                    sum += input[((n * in_channels + ic) * H_in + ih) * W_in + iw]
                         * weight[(ic * group_out + oc_local) * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
        output[((n * out_channels + oc) * H_out + oh) * W_out + ow] = sum;
    }
}

extern "C" void conv_transpose2d_forward_launcher(
    float* output,
    const float* input,
    const float* weight,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int height_out,
    int width_out,
    cudaStream_t stream
) {
    if (stride == 1 && kernel_size == 3) {
        dim3 block(32, 8);
        dim3 grid(
            (width_out + 31) / 32,
            (height_out + 7) / 8,
            batch_size * out_channels
        );
        conv_transpose2d_k3_s1<<<grid, block, 0, stream>>>(
            output, input, weight, in_channels, out_channels,
            height_in, width_in, height_out, width_out, padding, groups);
    } else {
        int total = batch_size * out_channels * height_out * width_out;
        int threads = 256;
        int blocks = (total + threads - 1) / threads;
        if (blocks > 65535) blocks = 65535;
        conv_transpose2d_general<<<blocks, threads, 0, stream>>>(
            output, input, weight, batch_size, in_channels, out_channels,
            height_in, width_in, height_out, width_out,
            kernel_size, stride, padding, groups);
    }
}
