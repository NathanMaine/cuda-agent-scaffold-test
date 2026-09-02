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
        cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
    }
    return handle;
}

torch::Tensor tensor_matmul_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be CUDA");
    TORCH_CHECK(B.is_cuda(), "B must be CUDA");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");

    int64_t b_dim = A.size(0);
    int64_t i_dim = A.size(1);
    int64_t j_dim = A.size(2);
    int64_t l_dim = A.size(3);
    int64_t k_dim = B.size(1);

    int M = static_cast<int>(b_dim * i_dim * j_dim);
    int K = static_cast<int>(l_dim);
    int N = static_cast<int>(k_dim);

    auto C = torch::empty({b_dim, i_dim, j_dim, k_dim}, A.options());

    cublasHandle_t handle = get_cublas_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cublasSetStream(handle, stream);

    float alpha = 1.0f;
    float beta = 0.0f;

    // Row-major C(M,N) = A(M,K) * B(K,N)
    // cuBLAS column-major: C^T(N,M) = B^T(N,K) * A^T(K,M)
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K,
                &alpha,
                B.data_ptr<float>(), N,
                A.data_ptr<float>(), K,
                &beta,
                C.data_ptr<float>(), N);

    return C;
}

void register_tensor_matmul(pybind11::module& m) {
    m.def("tensor_matmul_forward", &tensor_matmul_forward,
          "4D tensor-matrix multiplication via cuBLAS",
          py::arg("A"), py::arg("B"));
}

REGISTER_BINDING(tensor_matmul, register_tensor_matmul);
