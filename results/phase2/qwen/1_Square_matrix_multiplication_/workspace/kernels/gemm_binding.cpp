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
        // Enable TF32 for better performance on FP32 GEMM
        cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);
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

    // Row-major C = A * B using cuBLAS column-major convention:
    // cublasSgemm(handle, OP_N, OP_N, N, N, N, &alpha, B_ptr, N, A_ptr, N, &beta, C_ptr, N)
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