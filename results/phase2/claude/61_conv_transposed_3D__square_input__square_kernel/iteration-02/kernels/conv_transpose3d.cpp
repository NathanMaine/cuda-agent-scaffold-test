#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

#define CUDNN_CHECK(expr) \
  do { \
    cudnnStatus_t status = (expr); \
    if (status != CUDNN_STATUS_SUCCESS) { \
      TORCH_CHECK(false, "cuDNN error: ", cudnnGetErrorString(status)); \
    } \
  } while (0)

static cudnnHandle_t get_handle() {
    static thread_local cudnnHandle_t handle = nullptr;
    if (!handle) {
        CUDNN_CHECK(cudnnCreate(&handle));
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    CUDNN_CHECK(cudnnSetStream(handle, stream));
    return handle;
}

torch::Tensor conv_transpose3d_forward(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    TORCH_CHECK(input.is_cuda(), "Input must be CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight must be CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

    auto handle = get_handle();

    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(1) * groups;
    int kD = weight.size(2);
    int kH = weight.size(3);
    int kW = weight.size(4);

    // Compute output dimensions for transposed conv
    int D_out = (D_in - 1) * stride - 2 * padding + kD + output_padding;
    int H_out = (H_in - 1) * stride - 2 * padding + kH + output_padding;
    int W_out = (W_in - 1) * stride - 2 * padding + kW + output_padding;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // For transposed conv, we use cudnnConvolutionBackwardData
    // Input descriptor (this is the "dy" in backward data terms)
    cudnnTensorDescriptor_t input_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc));
    int input_dims[5] = {N, C_in, D_in, H_in, W_in};
    int input_strides[5] = {
        (int)(input.stride(0)), (int)(input.stride(1)),
        (int)(input.stride(2)), (int)(input.stride(3)), (int)(input.stride(4))
    };
    CUDNN_CHECK(cudnnSetTensorNdDescriptor(input_desc, CUDNN_DATA_FLOAT, 5, input_dims, input_strides));

    // Filter descriptor
    cudnnFilterDescriptor_t filter_desc;
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_desc));
    int filter_dims[5] = {C_in, C_out / groups, kD, kH, kW};
    CUDNN_CHECK(cudnnSetFilterNdDescriptor(filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 5, filter_dims));

    // Convolution descriptor
    cudnnConvolutionDescriptor_t conv_desc;
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
    int pad_arr[3] = {padding, padding, padding};
    int stride_arr[3] = {stride, stride, stride};
    int dilation_arr[3] = {1, 1, 1};
    CUDNN_CHECK(cudnnSetConvolutionNdDescriptor(conv_desc, 3, pad_arr, stride_arr, dilation_arr,
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    CUDNN_CHECK(cudnnSetConvolutionGroupCount(conv_desc, groups));
    CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, CUDNN_TENSOR_OP_MATH));

    // Output descriptor (this is the "dx" in backward data terms)
    cudnnTensorDescriptor_t output_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc));
    int output_dims[5] = {N, C_out, D_out, H_out, W_out};
    int output_strides[5] = {
        (int)(output.stride(0)), (int)(output.stride(1)),
        (int)(output.stride(2)), (int)(output.stride(3)), (int)(output.stride(4))
    };
    CUDNN_CHECK(cudnnSetTensorNdDescriptor(output_desc, CUDNN_DATA_FLOAT, 5, output_dims, output_strides));

    // Find best algorithm
    int algo_count = 0;
    cudnnConvolutionBwdDataAlgoPerf_t algo_perf[8];
    CUDNN_CHECK(cudnnFindConvolutionBackwardDataAlgorithm(
        handle, filter_desc, input_desc, conv_desc, output_desc,
        8, &algo_count, algo_perf));

    cudnnConvolutionBwdDataAlgo_t algo = algo_perf[0].algo;

    // Workspace
    size_t workspace_size = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, filter_desc, input_desc, conv_desc, output_desc,
        algo, &workspace_size));

    auto workspace = torch::empty({(long)workspace_size}, torch::TensorOptions().dtype(torch::kUInt8).device(input.device()));

    float alpha = 1.0f, beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle,
        &alpha,
        filter_desc, weight.data_ptr<float>(),
        input_desc, input.data_ptr<float>(),
        conv_desc,
        algo,
        workspace.data_ptr(),
        workspace_size,
        &beta,
        output_desc, output.data_ptr<float>()
    ));

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(input_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(output_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(filter_desc));
    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));

    return output;
}

void register_conv_transpose3d(pybind11::module& m) {
    m.def("conv_transpose3d_forward", &conv_transpose3d_forward,
          "cuDNN ConvTranspose3d forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("stride") = 1,
          py::arg("padding") = 0,
          py::arg("output_padding") = 0,
          py::arg("groups") = 1);
}

REGISTER_BINDING(conv_transpose3d, register_conv_transpose3d);
