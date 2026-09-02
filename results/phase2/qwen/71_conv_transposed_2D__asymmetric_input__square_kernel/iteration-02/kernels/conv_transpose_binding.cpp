#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose_launcher(
    float* output,
    const float* input,
    const float* weight,
    int N, int C_in, int C_out, int H_in, int W_in,
    int H_out, int W_out,
    int config,
    cudaStream_t stream
);

torch::Tensor conv_transpose_forward(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups,
    int config
) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(stride_h == 1 && stride_w == 1, "Only stride 1 supported");
    TORCH_CHECK(padding_h == 0 && padding_w == 0, "Only padding 0 supported");
    TORCH_CHECK(output_padding_h == 0 && output_padding_w == 0, "Only output_padding 0 supported");
    TORCH_CHECK(groups == 1, "Only groups=1 supported");
    TORCH_CHECK(weight.size(2) == 3 && weight.size(3) == 3, "Only 3x3 kernel supported");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    
    int H_out = H_in + 2;
    int W_out = W_in + 2;
    
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    conv_transpose_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        N, C_in, C_out, H_in, W_in,
        H_out, W_out,
        config,
        stream
    );
    
    return output;
}

void register_conv_transpose(pybind11::module& m) {
    m.def("conv_transpose_forward", &conv_transpose_forward,
          "ConvTranspose2d forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("stride_h"),
          py::arg("stride_w"),
          py::arg("padding_h"),
          py::arg("padding_w"),
          py::arg("output_padding_h"),
          py::arg("output_padding_w"),
          py::arg("groups"),
          py::arg("config") = 0);
}

REGISTER_BINDING(conv_transpose, register_conv_transpose);
