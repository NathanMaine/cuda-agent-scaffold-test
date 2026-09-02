#include <cuda_runtime.h>

// Fused kernel: each block computes ALL output channels for a spatial tile
// Grid: (W_tiles, H_tiles, batch_size) -- input loaded ONCE per ic, reused for all oc
__global__ void conv_transpose2d_fused_k3_s1(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int padding
) {
    extern __shared__ float smem[];
    float* s_input  = smem;           // [10][34] = 340 floats
    float* s_weight = smem + 340;     // [out_channels * 9] = 288 floats

    int ow_base = blockIdx.x * 32;
    int oh_base = blockIdx.y * 8;
    int n = blockIdx.z;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 32 + tx;

    int oh = oh_base + ty;
    int ow = ow_base + tx;
    bool valid = (oh < H_out && ow < W_out);

    float sums[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) sums[i] = 0.0f;

    for (int ic = 0; ic < in_channels; ic++) {
        int ih_base = oh_base + padding - 2;
        int iw_base = ow_base + padding - 2;

        // Load input tile: 10x34 = 340 floats
        for (int idx = tid; idx < 340; idx += 256) {
            int sh = idx / 34;
            int sw = idx % 34;
            int ih = ih_base + sh;
            int iw = iw_base + sw;
            float val = 0.0f;
            if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in)
                val = input[((n * in_channels + ic) * H_in + ih) * W_in + iw];
            s_input[idx] = val;
        }

        // Load weight slice for this ic: out_channels * 9 = 288 floats
        int w_base_ic = ic * out_channels * 9;
        for (int idx = tid; idx < 288; idx += 256) {
            s_weight[idx] = weight[w_base_ic + idx];
        }

        __syncthreads();

        if (valid) {
            int b0 = (ty + 2) * 34;
            int b1 = (ty + 1) * 34;
            int b2 = ty * 34;

            float i0 = s_input[b0 + tx + 2];
            float i1 = s_input[b0 + tx + 1];
            float i2 = s_input[b0 + tx    ];
            float i3 = s_input[b1 + tx + 2];
            float i4 = s_input[b1 + tx + 1];
            float i5 = s_input[b1 + tx    ];
            float i6 = s_input[b2 + tx + 2];
            float i7 = s_input[b2 + tx + 1];
            float i8 = s_input[b2 + tx    ];

            #pragma unroll
            for (int oc = 0; oc < 32; oc++) {
                int w = oc * 9;
                sums[oc] += i0 * s_weight[w    ] + i1 * s_weight[w + 1] + i2 * s_weight[w + 2]
                          + i3 * s_weight[w + 3] + i4 * s_weight[w + 4] + i5 * s_weight[w + 5]
                          + i6 * s_weight[w + 6] + i7 * s_weight[w + 7] + i8 * s_weight[w + 8];
            }
        }
        __syncthreads();
    }

    if (valid) {
        #pragma unroll
        for (int oc = 0; oc < 32; oc++) {
            output[((n * out_channels + oc) * H_out + oh) * W_out + ow] = sums[oc];
        }
    }
}

// General fallback kernel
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
    if (stride == 1 && kernel_size == 3 && groups == 1 && out_channels == 32) {
        dim3 block(32, 8);
        dim3 grid(
            (width_out + 31) / 32,
            (height_out + 7) / 8,
            batch_size
        );
        int smem_size = (340 + out_channels * 9) * sizeof(float);  // 2512 bytes
        conv_transpose2d_fused_k3_s1<<<grid, block, smem_size, stream>>>(
            output, input, weight, in_channels, out_channels,
            height_in, width_in, height_out, width_out, padding);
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
