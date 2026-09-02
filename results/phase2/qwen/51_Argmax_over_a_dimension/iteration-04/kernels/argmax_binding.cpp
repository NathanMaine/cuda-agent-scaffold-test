#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>

#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void argmax_launcher2(
    int64_t* output,
    const float* input,
    int batch,
    int dim1,
    int dim2,
    int config,
    cudaStream_t stream
);

torch::Tensor argmax_forward(torch::Tensor input, int dim, int config = 0) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(input.dim() == 3, "Input must be 3D");
    
    int batch = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    
    auto output = torch::empty({batch, dim2}, input.options().dtype(torch::kInt64));
    
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    argmax_launcher2(
        output.data_ptr<int64_t>(),
        input.data_ptr<float>(),
        batch, dim1, dim2,
        config,
        stream
    );
    
    return output;
}

void register_argmax(pybind11::module& m) {
    m.def("argmax_forward", &argmax_forward,
          "Argmax over dim 1",
          py::arg("input"),
          py::arg("dim"),
          py::arg("config") = 0);
}

REGISTER_BINDING(argmax, register_argmax);
