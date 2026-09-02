#include <cuda_runtime.h>
#include <cublas_v2.h>

static cublasHandle_t g_handle = nullptr;
static void* g_workspace = nullptr;
static const size_t WORKSPACE_SIZE = 64 * 1024 * 1024;  // 64MB

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int m, int n, int k,
    cudaStream_t stream
) {
    if (!g_handle) {
        cublasCreate(&g_handle);
        cudaMalloc(&g_workspace, WORKSPACE_SIZE);
    }
    cublasSetStream(g_handle, stream);
    cublasSetWorkspace(g_handle, g_workspace, WORKSPACE_SIZE);
    
    float alpha = 1.0f, beta = 0.0f;
    // C_col[m,n] = B_col[m,k] * A_col[k,n]
    // Using cublasGemmEx with TF32 compute
    cublasGemmEx(g_handle, CUBLAS_OP_N, CUBLAS_OP_N,
                m, n, k,
                &alpha,
                B, CUDA_R_32F, m,
                A, CUDA_R_32F, k,
                &beta,
                C, CUDA_R_32F, m,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT);
}
