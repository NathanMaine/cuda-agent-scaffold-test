#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream);
extern "C" void elu_inplace_launcher(float* data, float alpha, int n, cudaStream_t stream);

torch::Tensor elu_forward(torch::Tensor input, float alpha) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    elu_launcher(output.data_ptr<float>(), input.data_ptr<float>(),
                 alpha, input.numel(), stream);
    
    return output;
}

torch::Tensor elu_forward_inplace(torch::Tensor input, float alpha) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    elu_inplace_launcher(input.data_ptr<float>(), alpha, input.numel(), stream);
    return input;
}

void register_elu(pybind11::module& m) {
    m.def("elu_forward", &elu_forward, "ELU forward",
          py::arg("input"), py::arg("alpha") = 1.0f);
    m.def("elu_forward_inplace", &elu_forward_inplace, "ELU forward inplace",
          py::arg("input"), py::arg("alpha") = 1.0f);
}

REGISTER_BINDING(elu, register_elu);
