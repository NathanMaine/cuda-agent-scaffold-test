#include <cuda_runtime.h>
#include <cuda_fp16.h>

// Direct Transposed 3D Convolution Kernel
// Input: N x C x D x H x W
// Weight: K x C x KD x KH x KW
// Output: N x K x OD x OH x OW

// We will use a simple direct convolution approach.
// For each output element, we sum over the input and weight.
// To optimize, we can use shared memory to cache input tiles.

// Let's assume a block computes a tile of the output for a single batch element and a subset of output channels.
// Or, we can have each thread compute one output element.

// Given the constraints and the need for a quick first pass, let's try a simple grid-stride loop where each thread computes one output element.
// This is memory-bound but simple.

__global__ void conv_transpose3d_direct_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    int N, int C, int D, int H, int W,
    int K, int KD, int KH, int KW,
    int OD, int OH, int OW,
    int stride, int padding, int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * K * OD * OH * OW;
    
    if (idx >= total) return;
    
    // Decode indices
    int ow = idx % OW;
    int oh = (idx / OW) % OH;
    int od = (idx / (OW * OH)) % OD;
    int k = (idx / (OW * OH * OD)) % K;
    int n = idx / (OW * OH * OD * K);
    
    // Determine input channel group
    int c_group = k / (K / groups);
    int k_in_group = k % (K / groups);
    
    float sum = 0.0f;
    
    // Iterate over input channels in the group
    int c_per_group = C / groups;
    
    for (int c = 0; c < c_per_group; c++) {
        int c_global = c_group * c_per_group + c;
        
        // Iterate over kernel dimensions
        for (int kd = 0; kd < KD; kd++) {
            for (int kh = 0; kh < KH; kh++) {
                for (int kw = 0; kw < KW; kw++) {
                    // Transposed convolution mapping:
                    // out[od, oh, ow] += in[od*stride - kd + padding, oh*stride - kh + padding, ow*stride - kw + padding] * weight[k, c, kd, kh, kw]
                    
                    int id = od * stride - kd + padding;
                    int ih = oh * stride - kh + padding;
                    int iw = ow * stride - kw + padding;
                    
                    if (id >= 0 && id < D && ih >= 0 && ih < H && iw >= 0 && iw < W) {
                        float in_val = input[((n * C + c_global) * D + id) * H + ih) * W + iw];
                        float w_val = weight[((k * c_per_group + c) * KD + kd) * KH + kh) * KW + kw];
                        sum += in_val * w_val;
                    }
                }
            }
        }
    }
    
    output[idx] = sum;
}

extern "C" void conv_transpose3d_launcher(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D, int H, int W,
    int K, int KD, int KH, int KW,
    int OD, int OH, int OW,
    int stride, int padding, int groups,
    cudaStream_t stream
) {
    int total = N * K * OD * OH * OW;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    
    conv_transpose3d_direct_kernel<<<blocks, threads, 0, stream>>>(
        input, weight, output,
        N, C, D, H, W,
        K, KD, KH, KW,
        OD, OH, OW,
        stride, padding, groups
    );
}
