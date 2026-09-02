#include <cudnn.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDNN_CHECK(expr) do { \
    cudnnStatus_t s = (expr); \
    if (s != CUDNN_STATUS_SUCCESS) { \
        fprintf(stderr, "cuDNN error %d at %s:%d: %s\n", (int)s, __FILE__, __LINE__, cudnnGetErrorString(s)); \
        abort(); \
    } \
} while(0)

static cudnnHandle_t get_handle() {
    static cudnnHandle_t h = nullptr;
    if (!h) {
        CUDNN_CHECK(cudnnCreate(&h));
    }
    return h;
}

// Cached state for repeated calls with same config
static bool descriptors_initialized = false;
static cudnnTensorDescriptor_t input_desc = nullptr;
static cudnnTensorDescriptor_t output_desc = nullptr;
static cudnnFilterDescriptor_t filter_desc = nullptr;
static cudnnConvolutionDescriptor_t conv_desc = nullptr;
static cudnnConvolutionBwdDataAlgo_t cached_algo;
static size_t cached_workspace_size = 0;
static void* cached_workspace = nullptr;

extern "C" void conv_transpose2d_forward(
    float* output,
    const float* input,
    const float* weight,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int height_out,
    int width_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    cudaStream_t stream
) {
    cudnnHandle_t handle = get_handle();
    CUDNN_CHECK(cudnnSetStream(handle, stream));

    if (!descriptors_initialized) {
        CUDNN_CHECK(cudnnCreateTensorDescriptor(&input_desc));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(input_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
            batch_size, in_channels, height_in, width_in));

        CUDNN_CHECK(cudnnCreateTensorDescriptor(&output_desc));
        CUDNN_CHECK(cudnnSetTensor4dDescriptor(output_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
            batch_size, out_channels, height_out, width_out));

        CUDNN_CHECK(cudnnCreateFilterDescriptor(&filter_desc));
        CUDNN_CHECK(cudnnSetFilter4dDescriptor(filter_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
            in_channels, out_channels, kernel_size, kernel_size));

        CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc));
        CUDNN_CHECK(cudnnSetConvolution2dDescriptor(conv_desc,
            padding, padding, stride, stride, dilation, dilation,
            CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
        CUDNN_CHECK(cudnnSetConvolutionMathType(conv_desc, CUDNN_TENSOR_OP_MATH));

        int algo_count = 0;
        cudnnConvolutionBwdDataAlgoPerf_t algo_perf[8];
        CUDNN_CHECK(cudnnFindConvolutionBackwardDataAlgorithm(
            handle, filter_desc, input_desc, conv_desc, output_desc,
            8, &algo_count, algo_perf));
        cached_algo = algo_perf[0].algo;

        CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
            handle, filter_desc, input_desc, conv_desc, output_desc,
            cached_algo, &cached_workspace_size));

        if (cached_workspace_size > 0) {
            cudaMalloc(&cached_workspace, cached_workspace_size);
        }

        descriptors_initialized = true;
    }

    float alpha = 1.0f, beta = 0.0f;
    CUDNN_CHECK(cudnnConvolutionBackwardData(
        handle, &alpha,
        filter_desc, weight,
        input_desc, input,
        conv_desc, cached_algo, cached_workspace, cached_workspace_size,
        &beta,
        output_desc, output));
}
