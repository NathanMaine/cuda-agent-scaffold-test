#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

static cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (!handle) {
        cublasCreate(&handle);
    }
    return handle;
}

// Simple kernel to convert float to half
__global__ void float2half_kernel(const float* __restrict__ input, half* __restrict__ output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < n; i += stride) {
        output[i] = __float2half(input[i]);
    }
}

torch::Tensor tensor_matmul_forward(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be CUDA");
    TORCH_CHECK(B.is_cuda(), "B must be CUDA");
    TORCH_CHECK(A.is_contiguous(), "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B must be contiguous");

    int M = static_cast<int>(A.size(0) * A.size(1) * A.size(2));
    int K = static_cast<int>(A.size(3));
    int N = static_cast<int>(B.size(1));

    auto C = torch::empty({A.size(0), A.size(1), A.size(2), B.size(1)}, A.options());

    cublasHandle_t handle = get_cublas_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cublasSetStream(handle, stream);

    // Allocate FP16 buffers
    half *A_half, *B_half;
    int A_numel = M * K;
    int B_numel = K * N;
    cudaMalloc(&A_half, A_numel * sizeof(half));
    cudaMalloc(&B_half, B_numel * sizeof(half));

    // Convert to FP16
    int threads = 256;
    int blocks_A = (A_numel + threads - 1) / threads;
    int blocks_B = (B_numel + threads - 1) / threads;
    float2half_kernel<<<blocks_A, threads, 0, stream>>>(A.data_ptr<float>(), A_half, A_numel);
    float2half_kernel<<<blocks_B, threads, 0, stream>>>(B.data_ptr<float>(), B_half, B_numel);

    float alpha = 1.0f;
    float beta = 0.0f;

    // FP16 inputs, FP32 output, FP32 accumulation
    cublasGemmEx(handle,
                 CUBLAS_OP_N, CUBLAS_OP_N,
                 N, M, K,
                 &alpha,
                 B_half, CUDA_R_16F, N,
                 A_half, CUDA_R_16F, K,
                 &beta,
                 C.data_ptr<float>(), CUDA_R_32F, N,
                 CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    cudaFree(A_half);
    cudaFree(B_half);

    return C;
}

void register_tensor_matmul(pybind11::module& m) {
    m.def("tensor_matmul_forward", &tensor_matmul_forward,
          "4D tensor-matrix multiplication via cuBLAS",
          py::arg("A"), py::arg("B"));
}

REGISTER_BINDING(tensor_matmul, register_tensor_matmul);
