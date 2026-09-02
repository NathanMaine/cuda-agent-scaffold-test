#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void maxpool1d_launcher(
    const float* input,
    float* output,
    int batch_channels,
    int input_length,
    int output_length,
    int padding,
    cudaStream_t stream
);

torch::Tensor maxpool1d_forward(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");

    int batch = input.size(0);
    int channels = input.size(1);
    int input_length = input.size(2);

    int output_length = (input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({batch, channels, output_length}, input.options());

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    maxpool1d_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch * channels,
        input_length,
        output_length,
        padding,
        stream
    );

    return output;
}

void register_maxpool1d(pybind11::module& m) {
    m.def("maxpool1d_forward", &maxpool1d_forward, "MaxPool1D forward",
          py::arg("input"),
          py::arg("kernel_size"),
          py::arg("stride"),
          py::arg("padding"),
          py::arg("dilation"));
}

REGISTER_BINDING(maxpool1d, register_maxpool1d);
