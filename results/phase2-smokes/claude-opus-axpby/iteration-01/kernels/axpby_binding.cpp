#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void axpby_launcher(
    float* output,
    const float* a,
    const float* b,
    float alpha,
    int n,
    cudaStream_t stream
);

torch::Tensor axpby_forward(torch::Tensor a, torch::Tensor b, float alpha) {
    TORCH_CHECK(a.is_cuda(), "a must be CUDA");
    TORCH_CHECK(b.is_cuda(), "b must be CUDA");
    TORCH_CHECK(a.is_contiguous(), "a must be contiguous");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    
    auto output = torch::empty_like(a);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    axpby_launcher(
        output.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        alpha,
        a.numel(),
        stream
    );
    
    return output;
}

void register_axpby(pybind11::module& m) {
    m.def("axpby_forward", &axpby_forward, "AXPBY forward",
          py::arg("a"), py::arg("b"), py::arg("alpha"));
}

REGISTER_BINDING(axpby, register_axpby);
