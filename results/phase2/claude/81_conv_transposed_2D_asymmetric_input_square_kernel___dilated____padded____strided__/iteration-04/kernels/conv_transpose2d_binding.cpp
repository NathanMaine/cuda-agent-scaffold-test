#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose2d_forward(
    float* output,
    const float* input,
    const float* weight,
    int N, int C_in, int C_out,
    int H_in, int W_in,
    int H_out, int W_out,
    int K, int stride, int padding, int dilation,
    cudaStream_t stream
);

torch::Tensor conv_transpose2d_op(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(1);

    int H_out = (H_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
    int W_out = (W_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    conv_transpose2d_forward(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        N, C_in, C_out,
        H_in, W_in, H_out, W_out,
        kernel_size, stride, padding, dilation,
        stream
    );

    return output;
}

void register_conv_transpose2d(pybind11::module& m) {
    m.def("conv_transpose2d_op", &conv_transpose2d_op, "Custom ConvTranspose2d",
          py::arg("input"), py::arg("weight"), py::arg("kernel_size"),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"));
}

REGISTER_BINDING(conv_transpose2d, register_conv_transpose2d);
