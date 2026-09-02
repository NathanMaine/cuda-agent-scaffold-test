#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
    }
    return handle;
}

torch::Tensor gemm_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "B must be a CUDA tensor");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2D");
    TORCH_CHECK(A.size(0) == B.size(0), "A and B must have same rows");
    TORCH_CHECK(A.size(1) == B.size(1), "A and B must have same cols");

    int N = A.size(0);
    int K = A.size(1);

    auto C = torch::empty({N, N}, A.options());

    cublasHandle_t handle = get_cublas_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cublasSetStream(handle, stream);

    float alpha = 1.0f;
    float beta = 0.0f;

    // C = A * B, all row-major
    // cuBLAS is column-major, so we compute C^T = B^T * A^T
    // In column-major: C^T (N x N) = B^T (N x N) * A^T (N x N)
    // B^T in column-major = B in row-major (no transpose needed, just reinterpret)
    // A^T in column-major = A in row-major
    // So: cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, B_ptr, N, A_ptr, N, &beta, C_ptr, N)
    // Wait, let me think again.
    // Row-major A (N x K), Row-major B (K x N), Row-major C (N x N)
    // C = A * B
    // In column-major terms: C_cm = A_cm^T * B_cm^T... no.
    // Actually, if we store row-major matrices, we can use cuBLAS by transposing the problem.
    // C_rowmajor (N x N) = A_rowmajor (N x K) * B_rowmajor (K x N)
    // C_colmajor (N x N) = C_rowmajor^T = (A * B)^T = B^T * A^T
    // B^T in col-major = B_rowmajor stored as col-major (i.e., B with leading dim N)
    // A^T in col-major = A_rowmajor stored as col-major (i.e., A with leading dim K)
    // So: C_cm = B_cm * A_cm where B_cm is B_rowmajor (N x K) interpreted as col-major (K x N) -> no wait
    // Let me just use the standard trick:
    // For row-major C = A * B:
    //   cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, K, &alpha, B_ptr, N, A_ptr, K, &beta, C_ptr, N)
    // This computes C_colmajor(N,N) = B_colmajor(N,K) * A_colmajor(K,N)
    // B_colmajor(N,K) is B_rowmajor(K,N) read column by column = B_rowmajor transposed... 
    // Actually the standard approach: to compute row-major C = A*B using cuBLAS:
    //   cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, B, ldb, A, lda, &beta, C, ldc)
    // where A is m x k row-major, B is k x n row-major, C is m x n row-major
    // Here m=N, n=N, k=N (square)
    // So: cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, B_ptr, N, A_ptr, N, &beta, C_ptr, N)

    cublasSgemm(handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        N, N, N,
        &alpha,
        B.data_ptr<float>(), N,
        A.data_ptr<float>(), N,
        &beta,
        C.data_ptr<float>(), N);

    return C;
}

void register_gemm(pybind11::module& m) {
    m.def("gemm_forward", &gemm_forward, "cuBLAS GEMM forward", py::arg("A"), py::arg("B"));
}

REGISTER_BINDING(gemm, register_gemm);