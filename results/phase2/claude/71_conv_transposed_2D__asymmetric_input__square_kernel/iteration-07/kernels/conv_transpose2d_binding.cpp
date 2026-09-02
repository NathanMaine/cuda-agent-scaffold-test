#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose2d_forward_launcher(
    float* output,
    const float* input,
    const float* weight,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int height_out,
    int width_out,
    cudaStream_t stream
);

torch::Tensor conv_transpose2d_forward(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int out_channels = weight.size(1) * groups;

    int height_out = (height_in - 1) * stride - 2 * padding + kernel_size + output_padding;
    int width_out = (width_in - 1) * stride - 2 * padding + kernel_size + output_padding;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    conv_transpose2d_forward_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        height_in, width_in, kernel_size,
        stride, padding, output_padding, groups,
        height_out, width_out,
        stream
    );

    return output;
}

void register_conv_transpose2d(pybind11::module& m) {
    m.def("conv_transpose2d_forward", &conv_transpose2d_forward,
          "Custom CUDA ConvTranspose2d forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("kernel_size"),
          py::arg("stride") = 1,
          py::arg("padding") = 0,
          py::arg("output_padding") = 0,
          py::arg("groups") = 1);
}

REGISTER_BINDING(conv_transpose2d, register_conv_transpose2d);
