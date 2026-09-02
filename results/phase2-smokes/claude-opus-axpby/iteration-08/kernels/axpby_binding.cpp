#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void axpby_launcher(
    float* out,
    const float* a,
    const float* b,
    float alpha,
    int n,
    cudaStream_t stream
);

void axpby_inplace(torch::Tensor out, torch::Tensor a, torch::Tensor b, float alpha) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    axpby_launcher(
        out.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        alpha,
        static_cast<int>(a.numel()),
        stream
    );
}

torch::Tensor axpby_forward(torch::Tensor a, torch::Tensor b, float alpha) {
    auto out = torch::empty_like(a);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    axpby_launcher(
        out.data_ptr<float>(),
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        alpha,
        static_cast<int>(a.numel()),
        stream
    );
    return out;
}

void register_axpby(pybind11::module& m) {
    m.def("axpby_inplace", &axpby_inplace, "axpby inplace",
          py::arg("out"), py::arg("a"), py::arg("b"), py::arg("alpha"));
    m.def("axpby_forward", &axpby_forward, "axpby forward",
          py::arg("a"), py::arg("b"), py::arg("alpha"));
}

REGISTER_BINDING(axpby, register_axpby);
