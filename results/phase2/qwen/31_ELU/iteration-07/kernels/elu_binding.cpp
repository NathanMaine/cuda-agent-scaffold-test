#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void elu_launcher(
    float* output,
    const float* input,
    int n,
    float alpha,
    cudaStream_t stream
);

torch::Tensor elu_forward(torch::Tensor input, double alpha) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    elu_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        input.numel(),
        (float)alpha,
        stream
    );

    return output;
}

void register_elu(pybind11::module& m) {
    m.def("elu_forward", &elu_forward,
          "ELU forward",
          py::arg("input"),
          py::arg("alpha") = 1.0);
}

REGISTER_BINDING(elu, register_elu);
