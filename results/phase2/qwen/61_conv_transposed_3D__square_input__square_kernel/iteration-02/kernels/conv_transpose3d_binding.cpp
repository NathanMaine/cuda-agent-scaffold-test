#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void conv_transpose3d_launcher(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int D, int H, int W,
    int K, int KD, int KH, int KW,
    int OD, int OH, int OW,
    int stride, int padding, int groups,
    cudaStream_t stream
);

void register_conv_transpose3d(pybind11::module& m) {
    m.def("conv_transpose3d_forward", [](torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups) {
        TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
        TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
        TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
        TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

        int N = input.size(0);
        int C = input.size(1);
        int D = input.size(2);
        int H = input.size(3);
        int W = input.size(4);

        int K = weight.size(0);
        int Cg = weight.size(1);
        int KD = weight.size(2);
        int KH = weight.size(3);
        int KW = weight.size(4);

        int OD = (D - 1) * stride + KD - 2 * padding + output_padding;
        int OH = (H - 1) * stride + KH - 2 * padding + output_padding;
        int OW = (W - 1) * stride + KW - 2 * padding + output_padding;

        auto output = torch::empty({N, K, OD, OH, OW}, input.options());
        
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

        conv_transpose3d_launcher(
            input.data_ptr<float>(),
            weight.data_ptr<float>(),
            output.data_ptr<float>(),
            N, C, D, H, W,
            K, KD, KH, KW,
            OD, OH, OW,
            stride, padding, groups,
            stream
        );

        // Add bias if present
        if (bias.defined() && bias.numel() > 0) {
            // Simple bias addition kernel
            int total = N * K * OD * OH * OW;
            int threads = 256;
            int blocks = (total + threads - 1) / threads;
            
            // We need a kernel for bias addition. Let's define it inline or in a separate file.
            // For now, let's assume we can use a simple loop in the binding? No, must be CUDA.
            // Let's add a simple bias kernel in the .cu file and call it.
            
            extern "C" void add_bias_launcher(float* output, const float* bias, int N, int K, int OD, int OH, int OW, cudaStream_t stream);
            add_bias_launcher(output.data_ptr<float>(), bias.data_ptr<float>(), N, K, OD, OH, OW, stream);
        }

        return output;
    }, "ConvTranspose3D forward", py::arg("input"), py::arg("weight"), py::arg("bias"), py::arg("stride"), py::arg("padding"), py::arg("output_padding"), py::arg("groups"));
}

REGISTER_BINDING(conv_transpose3d, register_conv_transpose3d);
