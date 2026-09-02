#include <cuda_runtime.h>
#include <cublas_v2.h>

__global__ void transpose_weight_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int CI, int COKK
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= CI * COKK) return;
    int ckk = idx % COKK;
    int ci = idx / COKK;
    dst[ckk * CI + ci] = src[idx];
}

__global__ void col2im_gather_kernel(
    const float* __restrict__ cols,
    float* __restrict__ out,
    int N, int CO, int K, int HI, int WI, int HO, int WO,
    int S, int P, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * CO * HO * WO;
    if (idx >= total) return;

    int wo = idx % WO;
    int ho = (idx / WO) % HO;
    int co = (idx / (WO * HO)) % CO;
    int n  = idx / (WO * HO * CO);

    int KK = K * K;
    int spatial = HI * WI;
    float val = 0.0f;

    #pragma unroll
    for (int kh = 0; kh < 3; kh++) {
        int h_tmp = ho + P - kh * D;
        if (h_tmp < 0 || h_tmp % S != 0) continue;
        int hi = h_tmp / S;
        if (hi >= HI) continue;

        #pragma unroll
        for (int kw = 0; kw < 3; kw++) {
            int w_tmp = wo + P - kw * D;
            if (w_tmp < 0 || w_tmp % S != 0) continue;
            int wi = w_tmp / S;
            if (wi >= WI) continue;

            int col_ch = co * KK + kh * K + kw;
            val = cols[((long long)n * (CO * KK) + col_ch) * spatial + hi * WI + wi];
        }
    }
    out[idx] = val;
}

static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t h = nullptr;
    if (!h) cublasCreate(&h);
    return h;
}

static float* w_t_buf = nullptr;
static float* col_buf = nullptr;
static size_t w_t_alloc = 0;
static size_t col_alloc = 0;

extern "C" void conv_transpose2d_forward(
    float* output, const float* input, const float* weight,
    int N, int CI, int CO,
    int HI, int WI, int HO, int WO,
    int K, int S, int P, int D,
    cudaStream_t stream
) {
    cublasHandle_t handle = get_cublas_handle();
    cublasSetStream(handle, stream);

    int KK = K * K;
    int COKK = CO * KK;
    int spatial = HI * WI;

    size_t wt_bytes = (size_t)COKK * CI * sizeof(float);
    size_t col_bytes = (size_t)N * COKK * spatial * sizeof(float);

    if (wt_bytes > w_t_alloc) {
        if (w_t_buf) cudaFree(w_t_buf);
        cudaMalloc(&w_t_buf, wt_bytes);
        w_t_alloc = wt_bytes;
    }
    if (col_bytes > col_alloc) {
        if (col_buf) cudaFree(col_buf);
        cudaMalloc(&col_buf, col_bytes);
        col_alloc = col_bytes;
    }

    int tw = CI * COKK;
    transpose_weight_kernel<<<(tw + 255) / 256, 256, 0, stream>>>(weight, w_t_buf, CI, COKK);

    float alpha = 1.0f, beta = 0.0f;
    cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        spatial, COKK, CI,
        &alpha,
        input, spatial, (long long)CI * spatial,
        w_t_buf, CI, 0LL,
        &beta,
        col_buf, spatial, (long long)COKK * spatial,
        N
    );

    int total_out = N * CO * HO * WO;
    col2im_gather_kernel<<<(total_out + 255) / 256, 256, 0, stream>>>(
        col_buf, output, N, CO, K, HI, WI, HO, WO, S, P, D);
}
