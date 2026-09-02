#include <cuda_runtime.h>

__global__ void conv_tr2d_kernel(
    const float* __restrict__ inp,
    const float* __restrict__ wt,
    float* __restrict__ out,
    const int N, const int CI, const int CO,
    const int HI, const int WI,
    const int HO, const int WO,
    const int K, const int S, const int P, const int D
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * CO * HO * WO;
    if (idx >= total) return;

    const int wo = idx % WO;
    const int ho = (idx / WO) % HO;
    const int co = (idx / (WO * HO)) % CO;
    const int n  = idx / (WO * HO * CO);

    float val = 0.0f;
    for (int ci = 0; ci < CI; ci++) {
        for (int kh = 0; kh < K; kh++) {
            const int h_tmp = ho + P - kh * D;
            if (h_tmp < 0 || h_tmp % S != 0) continue;
            const int hi = h_tmp / S;
            if (hi >= HI) continue;
            for (int kw = 0; kw < K; kw++) {
                const int w_tmp = wo + P - kw * D;
                if (w_tmp < 0 || w_tmp % S != 0) continue;
                const int wi = w_tmp / S;
                if (wi >= WI) continue;
                val += inp[((n * CI + ci) * HI + hi) * WI + wi]
                     * wt[((ci * CO + co) * K + kh) * K + kw];
            }
        }
    }
    out[idx] = val;
}

extern "C" void conv_transpose2d_forward(
    float* output, const float* input, const float* weight,
    int N, int CI, int CO,
    int HI, int WI, int HO, int WO,
    int K, int S, int P, int D,
    cudaStream_t stream
) {
    const int total = N * CO * HO * WO;
    const int block = 256;
    const int grid = (total + block - 1) / block;
    conv_tr2d_kernel<<<grid, block, 0, stream>>>(
        input, weight, output, N, CI, CO, HI, WI, HO, WO, K, S, P, D);
}
