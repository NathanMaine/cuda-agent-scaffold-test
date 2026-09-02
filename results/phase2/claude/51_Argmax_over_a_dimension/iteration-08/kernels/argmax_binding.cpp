#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void argmax_dim1_launcher(
    const float* input,
    int64_t* output,
    int batch_size, int dim1, int dim2,
    cudaStream_t stream
);

torch::Tensor argmax_forward(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    
    auto output = torch::empty({batch_size, dim2}, 
        torch::TensorOptions().device(input.device()).dtype(torch::kInt64));
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    argmax_dim1_launcher(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        batch_size, dim1, dim2,
        stream
    );
    
    return output;
}

void register_argmax(pybind11::module& m) {
    m.def("argmax_forward", &argmax_forward, "Argmax over dim 1",
          py::arg("input"), py::arg("dim"));
}

REGISTER_BINDING(argmax, register_argmax);
