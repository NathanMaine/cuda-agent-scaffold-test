#include <cudnn.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDNN_CHECK(expr) do { \
    cudnnStatus_t s = (expr); \
    if (s != CUDNN_STATUS_SUCCESS) { \
        fprintf(stderr, "cuDNN error %d at %s:%d: %s\n", s, __FILE__, __LINE__, cudnnGetErrorString(s)); \
        abort(); \
    } \
} while(0)

static cudnnHandle_t handle = nullptr;
static bool handle_initialized = false;

static cudnnHandle_t get_handle() {
    if (!handle_initialized) {
        CUDNN_CHECK(cudnnCreate(&handle));
        handle_initialized = true;
    }
    return handle;
}

extern "C" void conv_transpose2d_forward_launcher(
    float* output,
    const float* input,
    const float* weight,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int height_out,
    int width_out,
    cudaStream_t stream
) {
    cudnnHandle_t h = get_handle();
    CUDNN_CHECK(cudnnSetStream(h, stream));

    // Input descriptor: NCHW
    cudnnTensorDescriptor_t input_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        batch_size, in_channels, height_in, width_in));

    // Output descriptor: NCHW
    cudnnTensorDescriptor_t output_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc));
    CUDNN_CHECK(cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        batch_size, out_channels, height_out, width_out));

    // Filter descriptor
    // For ConvTranspose2d: PyTorch weight is (in_channels, out_channels/groups, kH, kW)
    cudnnFilterDescriptor_t filter_desc;
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_desc));
    CUDNN_CHECK(cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        in_channels, out_channels / groups, kernel_size, kernel_size));

    // Convolution descriptor
    cudnnConvolutionDescriptor_t conv_desc;
    CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
    CUDNN_CHECK(cudnnSetConvolution2dDescriptor(conv_desc,
        padding, padding,   // padding
        stride, stride,     // stride
        1, 1,               // dilation
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
    if (groups > 1) {
        CUDNN_CHECK(cudnnSetConvolutionGroupCount(conv_desc, groups));
    }
    CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, CUDNN_TENSOR_OP_MATH));

    // ConvTranspose forward = cuDNN backward-data of a regular convolution
    // Find best algorithm
    int algo_count = 0;
    cudnnConvolutionBwdDataAlgoPerf_t perf_results[8];
    CUDNN_CHECK(cudnnFindConvolutionBackwardDataAlgorithm(
        h, filter_desc, input_desc, conv_desc, output_desc,
        8, &algo_count, perf_results));

    cudnnConvolutionBwdDataAlgo_t algo = perf_results[0].algo;

    // Workspace
    size_t workspace_size = 0;
    CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
        h, filter_desc, input_desc, conv_desc, output_desc, algo, &workspace_size));

    void* workspace = nullptr;
    if (workspace_size > 0) {
        cudaMalloc(&workspace, workspace_size);
    }

    float alpha = 1.0f, beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        h, &alpha,
        filter_desc, weight,
        input_desc, input,
        conv_desc, algo,
        workspace, workspace_size,
        &beta,
        output_desc, output));

    if (workspace) {
        cudaFree(workspace);
    }

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(input_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(output_desc));
    CUDNN_CHECK(cudnnDestroyFilterDescriptor(filter_desc));
    CUDNN_CHECK(cudnnDestroyConvolutionDescriptor(conv_desc));
}
