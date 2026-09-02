#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

static cublasHandle_t cublas_handle = nullptr;

static cublasHandle_t get_cublas_handle() {
    if (cublas_handle == nullptr) {
        cublasCreate(&cublas_handle);
        // Enable TF32 for better performance on Ampere+
        cublasSetMathMode(cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH);
    }
    return cublas_handle;
}

torch::Tensor matmul_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be CUDA");
    TORCH_CHECK(B.is_cuda(), "B must be CUDA");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B must be contiguous");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");

    int N = A.size(0);
    int K = A.size(1);
    int M = B.size(1);

    auto C = torch::empty({N, M}, A.options());

    float alpha = 1.0f;
    float beta = 0.0f;

    cublasHandle_t handle = get_cublas_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cublasSetStream(handle, stream);

    // cuBLAS uses column-major, so we compute B^T * A^T = (A*B)^T
    // which gives us A*B in row-major
    cublasSgemm(handle,
                CUBLAS_OP_N, CUBLAS_OP_N,
                M, N, K,
                &alpha,
                B.data_ptr<float>(), M,
                A.data_ptr<float>(), K,
                &beta,
                C.data_ptr<float>(), M);

    return C;
}

void register_matmul(pybind11::module& m) {
    m.def("matmul_forward", &matmul_forward, "Matrix multiplication via cuBLAS",
          py::arg("A"), py::arg("B"));
}

REGISTER_BINDING(matmul, register_matmul);