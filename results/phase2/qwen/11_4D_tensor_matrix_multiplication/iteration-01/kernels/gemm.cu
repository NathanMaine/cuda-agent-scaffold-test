#include <cuda_runtime.h>
#include <cublas_v2.h>

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int m, int n, int k,
    cudaStream_t stream
) {
    // C[m,n] = B[m,k] * A[k,n] in col-major
    // B is (l,k) row-major = (k,l) col-major, so B_col[k,l] with ld=k
    // A is (b*i*j, l) row-major = (l, b*i*j) col-major, so A_col[l, n] with ld=l
    // C is (b*i*j, k) row-major = (k, b*i*j) col-major, so C_col[k, n] with ld=k
    // C_col[k, n] = sum_l B_col[k,l] * A_col[l,n]
    // This is: C = B * A where B is (k,l) col-major, A is (l,n) col-major
    // cublasSgemm: C = alpha * op(A) * op(B) + beta * C
    // We want C_col = B_col * A_col
    // cublasSgemm(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)
    // computes C[m,n] = alpha * A[m,k] * B[k,n] + beta * C[m,n]
    // So A_param = B_col (k x l), B_param = A_col (l x n)
    // m = k_dim = 768, n = b*i*j, k = l = 256
    
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, stream);
    
    float alpha = 1.0f, beta = 0.0f;
    // C[m,n] = A[m,k] * B[k,n]
    // A = B_col: (m x k) = (768 x 256), lda = 768
    // B = A_col: (k x n) = (256 x 1048576), ldb = 256
    // C: (m x n) = (768 x 1048576), ldc = 768
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                m, n, k,
                &alpha,
                B, m,
                A, k,
                &beta,
                C, m);
    
    cublasDestroy(handle);
}
