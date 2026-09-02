#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void reverse_cumsum_launcher(
    float* output,
    const float* input,
    int rows,
    int cols,
    int config,
    cudaStream_t stream
);

torch::Tensor reverse_cumsum_forward(torch::Tensor input, int dim, int config) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(dim == 1, "Only dim=1 supported");

    auto output = torch::empty_like(input);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    int rows = input.size(0);
    int cols = input.size(1);

    reverse_cumsum_launcher(
        output.data_ptr<float>(),
        input.data_ptr<float>(),
        rows, cols, config, stream
    );

    return output;
}

void register_reverse_cumsum(pybind11::module& m) {
    m.def("reverse_cumsum_forward", &reverse_cumsum_forward,
          "Reverse cumulative sum",
          py::arg("input"),
          py::arg("dim") = 1,
          py::arg("config") = 1);
}

REGISTER_BINDING(reverse_cumsum, register_reverse_cumsum);
