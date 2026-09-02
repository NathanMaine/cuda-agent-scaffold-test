#include <cuda_runtime.h>
#include <cublas_v2.h>

static cublasHandle_t g_handle = nullptr;

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int m, int n, int k,
    cudaStream_t stream
) {
    if (!g_handle) {
        cublasCreate(&g_handle);
    }
    cublasSetStream(g_handle, stream);
    
    float alpha = 1.0f, beta = 0.0f;
    // C_col[m,n] = B_col[m,k] * A_col[k,n]
    // B is (l,k) row-major = (k,l) col-major: m=k_dim, lda=k_dim
    // A is (M,l) row-major = (l,M) col-major: k=l, ldb=l
    // C is (M,k) row-major = (k,M) col-major: m=k_dim, ldc=k_dim
    cublasSgemm(g_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                m, n, k,
                &alpha,
                B, m,
                A, k,
                &beta,
                C, m);
}
