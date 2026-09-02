#include <cuda_runtime.h>

#define TILE_W 32
#define TILE_H 8
#define MAX_KERNEL_SIZE 7

// Shared-memory tiled transposed conv2d kernel for stride=1
// Each block computes a TILE_H x TILE_W tile of output for one (batch, out_channel)
// Loads input tile into shared memory for data reuse across kernel positions
template<int K>
__global__ void conv_transpose2d_s1_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int padding, int groups
) {
    const int PAD_W = TILE_W + K - 1;
    const int PAD_H = TILE_H + K - 1;

    extern __shared__ float s_input[];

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
    int num_threads = TILE_W * TILE_H;

    int oh = oh_base + ty;
    int ow = ow_base + tx;

    float sum = 0.0f;
    int total_smem = PAD_H * PAD_W;

    for (int ic = ic_start; ic < ic_start + group_in; ic++) {
        // Input tile starts at (oh_base + padding - (K-1), ow_base + padding - (K-1))
        int ih_base = oh_base + padding - (K - 1);
        int iw_base = ow_base + padding - (K - 1);

        // Cooperative load of input tile into shared memory
        for (int idx = tid; idx < total_smem; idx += num_threads) {
            int sh = idx / PAD_W;
            int sw = idx % PAD_W;
            int ih = ih_base + sh;
            int iw = iw_base + sw;
            float val = 0.0f;
            if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
                val = input[((n * in_channels + ic) * H_in + ih) * W_in + iw];
            }
            s_input[idx] = val;
        }
        __syncthreads();

        if (oh < H_out && ow < W_out) {
            int w_off = (ic * group_out + oc_local) * K * K;
            #pragma unroll
            for (int kh = 0; kh < K; kh++) {
                #pragma unroll
                for (int kw = 0; kw < K; kw++) {
                    int sh = ty + (K - 1) - kh;
                    int sw = tx + (K - 1) - kw;
                    sum += s_input[sh * PAD_W + sw] * weight[w_off + kh * K + kw];
                }
            }
        }
        __syncthreads();
    }

    if (oh < H_out && ow < W_out) {
        output[((n * out_channels + oc) * H_out + oh) * W_out + ow] = sum;
    }
}

// General stride kernel (no shared memory tiling, direct computation)
__global__ void conv_transpose2d_general_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int kernel_size, int stride, int padding, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = gridDim.z * out_channels * H_out * W_out;

    // Grid-stride loop
    int boc_stride = blockDim.x * gridDim.x;
    for (int i = idx; i < total; i += boc_stride) {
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
    if (stride == 1) {
        dim3 block(TILE_W, TILE_H);
        dim3 grid(
            (width_out + TILE_W - 1) / TILE_W,
            (height_out + TILE_H - 1) / TILE_H,
            batch_size * out_channels
        );

        int pad_w, pad_h, smem_size;

        switch (kernel_size) {
            case 1:
                pad_w = TILE_W; pad_h = TILE_H;
                smem_size = pad_h * pad_w * sizeof(float);
                conv_transpose2d_s1_kernel<1><<<grid, block, smem_size, stream>>>(
                    output, input, weight, in_channels, out_channels,
                    height_in, width_in, height_out, width_out, padding, groups);
                break;
            case 3:
                pad_w = TILE_W + 2; pad_h = TILE_H + 2;
                smem_size = pad_h * pad_w * sizeof(float);
                conv_transpose2d_s1_kernel<3><<<grid, block, smem_size, stream>>>(
                    output, input, weight, in_channels, out_channels,
                    height_in, width_in, height_out, width_out, padding, groups);
                break;
            case 5:
                pad_w = TILE_W + 4; pad_h = TILE_H + 4;
                smem_size = pad_h * pad_w * sizeof(float);
                conv_transpose2d_s1_kernel<5><<<grid, block, smem_size, stream>>>(
                    output, input, weight, in_channels, out_channels,
                    height_in, width_in, height_out, width_out, padding, groups);
                break;
            case 7:
                pad_w = TILE_W + 6; pad_h = TILE_H + 6;
                smem_size = pad_h * pad_w * sizeof(float);
                conv_transpose2d_s1_kernel<7><<<grid, block, smem_size, stream>>>(
                    output, input, weight, in_channels, out_channels,
                    height_in, width_in, height_out, width_out, padding, groups);
                break;
            default: {
                int total = batch_size * out_channels * height_out * width_out;
                int threads = 256;
                int blocks_1d = (total + threads - 1) / threads;
                conv_transpose2d_general_kernel<<<blocks_1d, threads, 0, stream>>>(
                    output, input, weight, in_channels, out_channels,
                    height_in, width_in, height_out, width_out,
                    kernel_size, stride, padding, groups);
                break;
            }
        }
    } else {
        int total = batch_size * out_channels * height_out * width_out;
        int threads = 256;
        int blocks_1d = (total + threads - 1) / threads;
        conv_transpose2d_general_kernel<<<blocks_1d, threads, 0, stream>>>(
            output, input, weight, in_channels, out_channels,
            height_in, width_in, height_out, width_out,
            kernel_size, stride, padding, groups);
    }
}
