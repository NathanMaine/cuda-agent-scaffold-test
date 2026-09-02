#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void axpby_launcher(float* out,
                               const float* a,
                               const float* b,
                               float alpha,
                               int n,
                               int config,
                               cudaStream_t stream);

torch::Tensor axpby_forward(torch::Tensor a, torch::Tensor b, double alpha, int config) {
    auto out = torch::empty(a.sizes(), a.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    axpby_launcher(out.data_ptr<float>(),
                   a.data_ptr<float>(),
                   b.data_ptr<float>(),
                   (float)alpha,
                   (int)a.numel(),
                   config,
                   stream);
    return out;
}

void register_axpby(pybind11::module& m) {
    m.def("axpby_forward", &axpby_forward, "axpby kernel",
          py::arg("a"), py::arg("b"), py::arg("alpha"), py::arg("config") = 0);
}

REGISTER_BINDING(axpby, register_axpby);
