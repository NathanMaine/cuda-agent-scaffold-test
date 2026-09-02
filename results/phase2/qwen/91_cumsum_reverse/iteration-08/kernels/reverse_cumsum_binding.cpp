#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void reverse_cumsum_launcher(
    const float* input,
    float* output,
    int rows,
    int cols,
    int config,
    cudaStream_t stream
);

torch::Tensor reverse_cumsum_forward(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    
    int rows = input.size(0);
    int cols = input.size(1);
    
    auto output = torch::empty_like(input);
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    reverse_cumsum_launcher(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        rows,
        cols,
        0,
        stream
    );
    
    return output;
}

void register_reverse_cumsum(pybind11::module& m) {
    m.def("reverse_cumsum_forward", &reverse_cumsum_forward,
          "Reverse cumulative sum along dim=1",
          py::arg("input"));
}

REGISTER_BINDING(reverse_cumsum, register_reverse_cumsum);
