#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void sigmoid_launcher(
    float* output,
    const float* input,
    int n,
    int config,
    cudaStream_t stream
);

torch::Tensor sigmoid_forward(torch::Tensor input, int config = 0) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    sigmoid_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        config,
        stream
    );
    
    return output;
}

void register_sigmoid(pybind11::module& m) {
    m.def("sigmoid_forward", &sigmoid_forward, 
          "Custom sigmoid kernel",
          py::arg("input"),
          py::arg("config") = 0);
}

REGISTER_BINDING(sigmoid, register_sigmoid);
