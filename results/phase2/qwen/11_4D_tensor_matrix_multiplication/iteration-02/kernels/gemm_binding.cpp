#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int M, int N, int K,
    cudaStream_t stream
);

torch::Tensor gemm_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be CUDA");
    TORCH_CHECK(B.is_cuda(), "B must be CUDA");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B must be contiguous");
    
    auto sizes = A.sizes();
    int b = sizes[0], i = sizes[1], j = sizes[2], l = sizes[3];
    int k = B.size(1);
    
    int M = b * i * j;
    int N = k;
    int K = l;
    
    auto C = torch::empty({b, i, j, k}, A.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    gemm_launcher(
        C.data_ptr<float>(),
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        M, N, K,
        stream
    );
    
    return C;
}

void register_gemm(pybind11::module& m) {
    m.def("gemm_forward", &gemm_forward, "4D tensor-matrix multiplication", py::arg("A"), py::arg("B"));
}

REGISTER_BINDING(gemm, register_gemm);
