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

void axpby_forward(torch::Tensor output, torch::Tensor a, torch::Tensor b, float alpha) {
    axpby_launcher(
        output.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        alpha,
        a.numel(),
        c10::cuda::getCurrentCUDAStream().stream()
    );
}

void register_axpby(pybind11::module& m) {
    m.def("axpby_forward", &axpby_forward, "AXPBY forward",
          py::arg("output"), py::arg("a"), py::arg("b"), py::arg("alpha"));
}

REGISTER_BINDING(axpby, register_axpby);
