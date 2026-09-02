#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cudnn.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include "../binding_registry.h"

// Helper to get cuDNN handle
static cudnnHandle_t get_cudnn_handle() {
    static cudnnHandle_t handle = nullptr;
    if (!handle) {
        cudnnCreate(&handle);
    }
    return handle;
}

// Helper to create tensor descriptor
static cudnnTensorDescriptor_t create_tensor_desc(const torch::Tensor& tensor) {
    cudnnTensorDescriptor_t desc;
    cudnnCreateTensorDescriptor(&desc);
    
    int64_t N = tensor.size(0);
    int64_t C = tensor.size(1);
    int64_t H = tensor.size(2);
    int64_t W = tensor.size(3);
    
    cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, H, W);
    return desc;
}

// Helper to create filter descriptor
static cudnnFilterDescriptor_t create_filter_desc(int C, int K, int H, int W) {
    cudnnFilterDescriptor_t desc;
    cudnnCreateFilterDescriptor(&desc);
    cudnnSetFilter4dDescriptor(desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, C, K, H, W);
    return desc;
}

// Helper to create conv descriptor
static cudnnConvolutionDescriptor_t create_conv_desc(int kH, int kW, int dH, int dW, int padH, int padW, int strideH, int strideW, int groups) {
    cudnnConvolutionDescriptor_t desc;
    cudnnCreateConvolutionDescriptor(&desc);
    cudnnSetConvolution2dDescriptor(desc, kH, kW, dH, dW, padH, padW, strideH, strideW, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
    
    // Set groups
    cudnnSetConvolutionGroupCount(desc, groups);
    
    return desc;
}

// Helper to create conv transpose descriptor
static cudnnConvolutionDescriptor_t create_conv_transpose_desc(int kH, int kW, int dH, int dW, int padH, int padW, int strideH, int strideW, int groups) {
    cudnnConvolutionDescriptor_t desc;
    cudnnCreateConvolutionDescriptor(&desc);
    cudnnSetConvolution2dDescriptor(desc, kH, kW, dH, dW, padH, padW, strideH, strideW, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT);
    
    // Set groups
    cudnnSetConvolutionGroupCount(desc, groups);
    
    return desc;
}

// Helper to destroy descriptors
static void destroy_descs(cudnnTensorDescriptor_t x_desc, cudnnFilterDescriptor_t w_desc, cudnnTensorDescriptor_t y_desc, cudnnConvolutionDescriptor_t conv_desc, cudnnTensorDescriptor_t bias_desc) {
    if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
    if (w_desc) cudnnDestroyFilterDescriptor(w_desc);
    if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
    if (conv_desc) cudnnDestroyConvolutionDescriptor(conv_desc);
    if (bias_desc) cudnnDestroyTensorDescriptor(bias_desc);
}

// Forward function for ConvTranspose2d
torch::Tensor conv_transpose_forward(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups,
    bool use_bias
) {
    TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
    TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
    TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");

    auto cudnn_handle = get_cudnn_handle();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    cudnnSetStream(cudnn_handle, stream);

    // Get dimensions
    int64_t N = input.size(0);
    int64_t C_in = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t C_out = weight.size(0);
    int64_t K = weight.size(2);
    int64_t K_w = weight.size(3);

    // Calculate output dimensions
    int64_t H_out = (H_in - 1) * stride_h - 2 * padding_h + K + output_padding_h;
    int64_t W_out = (W_in - 1) * stride_w - 2 * padding_w + K_w + output_padding_w;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Create descriptors
    cudnnTensorDescriptor_t x_desc = create_tensor_desc(input);
    cudnnFilterDescriptor_t w_desc = create_filter_desc(C_out, C_in / groups, K, K_w);
    cudnnTensorDescriptor_t y_desc = create_tensor_desc(output);
    cudnnConvolutionDescriptor_t conv_desc = create_conv_transpose_desc(K, K_w, 0, 0, padding_h, padding_w, stride_h, stride_w, groups);
    
    // Bias descriptor
    cudnnTensorDescriptor_t bias_desc = nullptr;
    void* bias_ptr = nullptr;
    if (use_bias) {
        TORCH_CHECK(bias.is_cuda(), "Bias must be a CUDA tensor");
        TORCH_CHECK(bias.is_contiguous(), "Bias must be contiguous");
        bias_ptr = bias.data_ptr<float>();
        bias_desc = cudnnCreateTensorDescriptor();
        cudnnSetTensor4dDescriptor(bias_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, C_out, 1, 1);
    }

    // Get workspace size
    size_t workspace_size = 0;
    cudnnGetConvolutionTransposeForwardWorkspaceSize(cudnn_handle, x_desc, w_desc, conv_desc, y_desc, &workspace_size);
    
    // Allocate workspace
    void* workspace = nullptr;
    if (workspace_size > 0) {
        workspace = c10::cuda::CUDACachingAllocator::get()->allocate(workspace_size);
    }

    // Set math type
    cudnnSetConvolutionMathType(conv_desc, CUDNN_TENSOR_OP_MATH);

    // Get algorithm
    cudnnConvolutionBwdFilterAlgo_t algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
    // For forward, we use CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM or similar
    // Actually, for conv transpose forward, we use cudnnConvolutionForwardAlgo_t
    cudnnConvolutionFwdAlgo_t fwd_algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;

    // Execute
    float alpha = 1.0f;
    float beta = 0.0f;
    
    cudnnStatus_t status = cudnnConvolutionTransposeForward(
        cudnn_handle,
        &alpha,
        x_desc,
        input.data_ptr<float>(),
        w_desc,
        weight.data_ptr<float>(),
        conv_desc,
        fwd_algo,
        workspace,
        workspace_size,
        &beta,
        y_desc,
        output.data_ptr<float>()
    );

    TORCH_CHECK(status == CUDNN_STATUS_SUCCESS, "cuDNN ConvTransposeForward failed: ", cudnnGetErrorString(status));

    // Add bias if needed
    if (use_bias) {
        float alpha_bias = 1.0f;
        float beta_bias = 1.0f;
        status = cudnnAddTensor(
            cudnn_handle,
            &alpha_bias,
            bias_desc,
            bias_ptr,
            &beta_bias,
            y_desc,
            output.data_ptr<float>()
        );
        TORCH_CHECK(status == CUDNN_STATUS_SUCCESS, "cuDNN AddTensor failed: ", cudnnGetErrorString(status));
    }

    // Cleanup
    destroy_descs(x_desc, w_desc, y_desc, conv_desc, bias_desc);

    return output;
}

void register_conv_transpose(pybind11::module& m) {
    m.def("conv_transpose_forward", &conv_transpose_forward,
          "ConvTranspose2d forward",
          py::arg("input"),
          py::arg("weight"),
          py::arg("bias"),
          py::arg("stride_h"),
          py::arg("stride_w"),
          py::arg("padding_h"),
          py::arg("padding_w"),
          py::arg("output_padding_h"),
          py::arg("output_padding_w"),
          py::arg("groups"),
          py::arg("use_bias"));
}

REGISTER_BINDING(conv_transpose, register_conv_transpose);
