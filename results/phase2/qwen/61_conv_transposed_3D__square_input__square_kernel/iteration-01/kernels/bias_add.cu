#include <cuda_runtime.h>

__global__ void add_bias_kernel(float* output, const float* bias, int N, int K, int OD, int OH, int OW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * K * OD * OH * OW;
    if (idx < total) {
        int k = (idx / (OD * OH * OW)) % K;
        output[idx] += bias[k];
    }
}

extern "C" void add_bias_launcher(float* output, const float* bias, int N, int K, int OD, int OH, int OW, cudaStream_t stream) {
    int total = N * K * OD * OH * OW;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    add_bias_kernel<<<blocks, threads, 0, stream>>>(output, bias, N, K, OD, OH, OW);
}
