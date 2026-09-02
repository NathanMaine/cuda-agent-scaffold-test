#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cudnn.h>
#include "../binding_registry.h"

#define CUDNN_CHECK(expr) do { \
    cudnnStatus_t s_ = (expr); \
    TORCH_CHECK(s_ == CUDNN_STATUS_SUCCESS, "cuDNN error: ", cudnnGetErrorString(s_)); \
} while(0)

static cudnnHandle_t get_handle() {
    static cudnnHandle_t h = nullptr;
    if (!h) CUDNN_CHECK(cudnnCreate(&h));
    return h;
}

static bool cached = false;
static cudnnTensorDescriptor_t in_desc = nullptr, out_desc = nullptr;
static cudnnFilterDescriptor_t w_desc = nullptr;
static cudnnConvolutionDescriptor_t c_desc = nullptr;
static cudnnConvolutionBwdDataAlgo_t algo;
static size_t ws_size = 0;
static void* ws_ptr = nullptr;

torch::Tensor conv_transpose2d_op(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "Tensors must be CUDA");
    TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(), "Tensors must be contiguous");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(1);
    int H_out = (H_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;
    int W_out = (W_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    cudnnHandle_t handle = get_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    CUDNN_CHECK(cudnnSetStream(handle, stream));

    if (!cached) {
        CUDNN_CHECK(cudnnCreateTensorDescriptor(&in_desc));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(in_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C_in, H_in, W_in));

        CUDNN_CHECK(cudnnCreateTensorDescriptor(&out_desc));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(out_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C_out, H_out, W_out));

        CUDNN_CHECK(cudnnCreateFilterDescriptor(&w_desc));
        CUDNN_CHECK(cudnnSetFilter4dDescriptor(w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, C_in, C_out, kernel_size, kernel_size));

        CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&c_desc));
        CUDNN_CHECK(cudnnSetConvolution2dDescriptor(c_desc, padding, padding, stride, stride, dilation, dilation, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
        CUDNN_CHECK(cudnnSetConvolutionMathType(c_desc, CUDNN_TENSOR_OP_MATH));

        int cnt = 0;
        cudnnConvolutionBwdDataAlgoPerf_t perf[8];
        CUDNN_CHECK(cudnnFindConvolutionBackwardDataAlgorithm(handle, w_desc, in_desc, c_desc, out_desc, 8, &cnt, perf));
        algo = perf[0].algo;

        CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(handle, w_desc, in_desc, c_desc, out_desc, algo, &ws_size));
        if (ws_size > 0) cudaMalloc(&ws_ptr, ws_size);
        cached = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(handle, &alpha, w_desc, weight.data_ptr<float>(), in_desc, input.data_ptr<float>(), c_desc, algo, ws_ptr, ws_size, &beta, out_desc, output.data_ptr<float>()));

    return output;
}

void register_conv_transpose2d(pybind11::module& m) {
    m.def("conv_transpose2d_op", &conv_transpose2d_op, "cuDNN ConvTranspose2d",
          py::arg("input"), py::arg("weight"), py::arg("kernel_size"),
          py::arg("stride"), py::arg("padding"), py::arg("dilation"));
}

REGISTER_BINDING(conv_transpose2d, register_conv_transpose2d);
