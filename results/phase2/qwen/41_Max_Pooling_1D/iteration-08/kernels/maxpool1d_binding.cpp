#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void maxpool1d_launcher(
    float* output,
    const float* input,
    int batch,
    int channels,
    int seq_len,
    int out_len,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int config,
    cudaStream_t stream
);

torch::Tensor maxpool1d_forward(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int config
) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    
    int batch = input.size(0);
    int channels = input.size(1);
    int seq_len = input.size(2);
    
    int out_len = (seq_len + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({batch, channels, out_len}, input.options());
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    maxpool1d_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        batch, channels, seq_len, out_len,
        kernel_size, stride, padding, dilation,
        config,
        stream
    );
    
    return output;
}

void register_maxpool1d(pybind11::module& m) {
    m.def("maxpool1d_forward", &maxpool1d_forward,
          "MaxPool1D forward",
          py::arg("input"),
          py::arg("kernel_size"),
          py::arg("stride"),
          py::arg("padding"),
          py::arg("dilation"),
          py::arg("config") = 0);
}

REGISTER_BINDING(maxpool1d, register_maxpool1d);
