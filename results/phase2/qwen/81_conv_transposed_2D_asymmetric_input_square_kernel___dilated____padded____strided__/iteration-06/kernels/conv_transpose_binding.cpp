#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose2d_launcher(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation,
    int config,
    cudaStream_t stream
);

torch::Tensor conv_transpose2d_forward(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int config
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(1);
    auto K = weight.size(2);

    int H_out = (H_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;
    int W_out = (W_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;

    torch::Tensor output;
    if (config == 0) {
        output = torch::zeros({N, C_out, H_out, W_out}, input.options());
    } else {
        output = torch::empty({N, C_out, H_out, W_out}, input.options());
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    conv_transpose2d_launcher(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in, H_out, W_out,
        K, stride, padding, dilation,
        config,
        stream
    );

    return output;
}

void register_conv_transpose(pybind11::module& m) {
    m.def("conv_transpose2d_forward", &conv_transpose2d_forward,
          "Custom conv transpose 2D",
          py::arg("input"), py::arg("weight"),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"),
          py::arg("config") = 0);
}

REGISTER_BINDING(conv_transpose, register_conv_transpose);
