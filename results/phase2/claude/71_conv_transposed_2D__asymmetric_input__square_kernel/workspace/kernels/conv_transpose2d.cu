#include <cuda_runtime.h>

__constant__ float c_weight[32 * 32 * 9];

// Single-pass: all 32 oc at once, constant memory for weights
// __launch_bounds__ ensures compiler allocates enough registers without spilling
__launch_bounds__(256, 2)
__global__ void conv_transpose2d_fused_k3_s1(
    float* __restrict__ output,
    const float* __restrict__ input,
    int in_channels, int out_channels,
    int H_in, int W_in, int H_out, int W_out,
    int padding
) {
    __shared__ float s_input[10 * 34];

    int ow_base = blockIdx.x * 32;
    int oh_base = blockIdx.y * 8;
    int n = blockIdx.z;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 32 + tx;

    int oh = oh_base + ty;
    int ow = ow_base + tx;
    bool valid = (oh < H_out && ow < W_out);

    float s00=0,s01=0,s02=0,s03=0,s04=0,s05=0,s06=0,s07=0;
    float s08=0,s09=0,s10=0,s11=0,s12=0,s13=0,s14=0,s15=0;
    float s16=0,s17=0,s18=0,s19=0,s20=0,s21=0,s22=0,s23=0;
    float s24=0,s25=0,s26=0,s27=0,s28=0,s29=0,s30=0,s31=0;

    for (int ic = 0; ic < in_channels; ic++) {
        int ih_base = oh_base + padding - 2;
        int iw_base = ow_base + padding - 2;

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

            int wb = ic * 32 * 9;

            #define ACC(S, OC) { int w = wb + (OC)*9; \
                S += i0*c_weight[w] + i1*c_weight[w+1] + i2*c_weight[w+2] \
                   + i3*c_weight[w+3] + i4*c_weight[w+4] + i5*c_weight[w+5] \
                   + i6*c_weight[w+6] + i7*c_weight[w+7] + i8*c_weight[w+8]; }
            ACC(s00, 0); ACC(s01, 1); ACC(s02, 2); ACC(s03, 3);
            ACC(s04, 4); ACC(s05, 5); ACC(s06, 6); ACC(s07, 7);
            ACC(s08, 8); ACC(s09, 9); ACC(s10,10); ACC(s11,11);
            ACC(s12,12); ACC(s13,13); ACC(s14,14); ACC(s15,15);
            ACC(s16,16); ACC(s17,17); ACC(s18,18); ACC(s19,19);
            ACC(s20,20); ACC(s21,21); ACC(s22,22); ACC(s23,23);
            ACC(s24,24); ACC(s25,25); ACC(s26,26); ACC(s27,27);
            ACC(s28,28); ACC(s29,29); ACC(s30,30); ACC(s31,31);
            #undef ACC
        }
        __syncthreads();
    }

    if (valid) {
        #define WR(S, OC) output[((n*out_channels+(OC))*H_out+oh)*W_out+ow] = S;
        WR(s00, 0); WR(s01, 1); WR(s02, 2); WR(s03, 3);
        WR(s04, 4); WR(s05, 5); WR(s06, 6); WR(s07, 7);
        WR(s08, 8); WR(s09, 9); WR(s10,10); WR(s11,11);
        WR(s12,12); WR(s13,13); WR(s14,14); WR(s15,15);
        WR(s16,16); WR(s17,17); WR(s18,18); WR(s19,19);
        WR(s20,20); WR(s21,21); WR(s22,22); WR(s23,23);
        WR(s24,24); WR(s25,25); WR(s26,26); WR(s27,27);
        WR(s28,28); WR(s29,29); WR(s30,30); WR(s31,31);
        #undef WR
    }
}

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
    float* output, const float* input, const float* weight,
    int batch_size, int in_channels, int out_channels,
    int height_in, int width_in, int kernel_size,
    int stride, int padding, int output_padding, int groups,
    int height_out, int width_out, cudaStream_t stream
) {
    if (stride == 1 && kernel_size == 3 && groups == 1 && out_channels == 32 && in_channels == 32) {
        cudaMemcpyToSymbol(c_weight, weight, 32*32*9*sizeof(float), 0, cudaMemcpyDeviceToDevice);
        dim3 block(32, 8);
        dim3 grid((width_out+31)/32, (height_out+7)/8, batch_size);
        conv_transpose2d_fused_k3_s1<<<grid, block, 0, stream>>>(
            output, input, in_channels, out_channels,
            height_in, width_in, height_out, width_out, padding);
    } else {
        int total = batch_size * out_channels * height_out * width_out;
        int threads = 256;
        int blocks = min((total + threads - 1) / threads, 65535);
        conv_transpose2d_general<<<blocks, threads, 0, stream>>>(
            output, input, weight, batch_size, in_channels, out_channels,
            height_in, width_in, height_out, width_out,
            kernel_size, stride, padding, groups);
    }
}
