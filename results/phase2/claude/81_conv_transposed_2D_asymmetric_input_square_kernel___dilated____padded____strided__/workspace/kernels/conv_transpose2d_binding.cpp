#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose2d_forward(
    float* output, const float* input, const float* weight,
    int N, int CI, int CO,
    int HI, int WI, int HO, int WO,
    int K, int S, int P, int D,
    cudaStream_t stream
);

torch::Tensor conv_transpose2d_op(
    torch::Tensor input, torch::Tensor weight,
    int K, int S, int P, int D
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

    const int N = input.size(0);
    const int CI = input.size(1);
    const int HI = input.size(2);
    const int WI = input.size(3);
    const int CO = weight.size(1);

    const int HO = (HI - 1) * S - 2 * P + D * (K - 1) + 1;
    const int WO = (WI - 1) * S - 2 * P + D * (K - 1) + 1;

    auto output = torch::empty({N, CO, HO, WO}, input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    conv_transpose2d_forward(
        output.data_ptr<float>(), input.data_ptr<float>(), weight.data_ptr<float>(),
        N, CI, CO, HI, WI, HO, WO, K, S, P, D, stream
    );

    return output;
}

void register_conv_transpose2d(pybind11::module& m) {
    m.def("conv_transpose2d_op", &conv_transpose2d_op, "ConvTranspose2d",
          py::arg("input"), py::arg("weight"),
          py::arg("K"), py::arg("S"), py::arg("P"), py::arg("D"));
}

REGISTER_BINDING(conv_transpose2d, register_conv_transpose2d);
