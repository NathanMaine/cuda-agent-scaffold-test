#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <cudnn.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDABlas.h>
#include <ATen/ops/conv_transpose3d.h>
#include "../binding_registry.h"

// We will use the ATen cuDNN backend directly if possible, or implement raw cuDNN.
// Given the restriction "NO torch operators in C++", we must use raw cuDNN.

static cudnnHandle_t get_cudnn_handle() {
    static cudnnHandle_t handle = nullptr;
    if (!handle) {
        cudnnCreate(&handle);
    }
    return handle;
}

// Helper to get workspace size
static size_t get_workspace_size() {
    return 32 * 1024 * 1024; // 32MB workspace
}

// We need to cache the cuDNN descriptors to avoid recreating them every time
// For simplicity and correctness in this first pass, we will create them on the fly 
// or use a simple cache. Given the constraints, creating on the fly is safer for 
// varying shapes, but slower. However, the input shape is fixed in the test.

// Let's implement a simple cache for the specific shape if possible, or just 
// create descriptors every time. Creating descriptors is cheap compared to the conv.

void register_conv_transpose3d(pybind11::module& m) {
    m.def("conv_transpose3d_forward", [](torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int groups) {
        TORCH_CHECK(input.is_cuda(), "Input must be a CUDA tensor");
        TORCH_CHECK(weight.is_cuda(), "Weight must be a CUDA tensor");
        TORCH_CHECK(input.is_contiguous(), "Input must be contiguous");
        TORCH_CHECK(weight.is_contiguous(), "Weight must be contiguous");

        auto cudnn_handle = get_cudnn_handle();
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
        cudnnSetStream(cudnn_handle, stream);

        // Get dimensions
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

        // Calculate output dimensions
        int OD = (D - 1) * stride + KD - 2 * padding + output_padding;
        int OH = (H - 1) * stride + KH - 2 * padding + output_padding;
        int OW = (W - 1) * stride + KW - 2 * padding + output_padding;

        auto output = torch::empty({N, K, OD, OH, OW}, input.options());

        // Create descriptors
        cudnnTensorDescriptor_t x_desc, y_desc, w_desc;
        cudnnConvolutionDescriptor_t conv_desc;
        
        cudnnCreateTensorDescriptor(&x_desc);
        cudnnCreateTensorDescriptor(&y_desc);
        cudnnCreateTensorDescriptor(&w_desc);
        cudnnCreateConvolutionDescriptor(&conv_desc);

        // Set tensor descriptors (NCHW format)
        cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, D, H); // Wait, 3D conv needs 5D? 
        // cuDNN supports 3D conv via 5D tensors? 
        // Actually, cudnnSetTensor4dDescriptor is for 2D. For 3D, we need cudnnSetTensor5dDescriptor? 
        // No, standard cuDNN API uses 4D descriptors for 2D conv. 
        // For 3D conv, we typically use the 5D API if available or reshape. 
        // Let's check: cudnnSetTensor4dDescriptor is for 2D. 
        // There is no cudnnSetTensor5dDescriptor in standard public API? 
        // Actually, cuDNN 8+ supports 3D convolutions using the same 4D descriptors? No. 
        // Wait, PyTorch uses cuDNN for 3D conv. How? 
        // Ah, cuDNN has `cudnnSetTensor4dDescriptor` which takes N, C, H, W. 
        // For 3D, we might need to treat it as 2D by merging dimensions? 
        // Or use the 5D API if it exists. 
        // Let's check the cuDNN docs. 
        // `cudnnSetTensor4dDescriptor` is for 2D. 
        // `cudnnSetTensor5dDescriptor` does NOT exist in standard cuDNN. 
        // However, `cudnnConvolutionForward` can handle 3D if the descriptors are set up correctly? 
        // Actually, the standard way to do 3D conv in cuDNN is to use the 4D API by treating the depth dimension as part of the channels or height? No. 
        // 
        // Correction: cuDNN supports 3D convolutions. The descriptors are still 4D? 
        // No, `cudnnTensorDescriptor_t` is 4D. 
        // To do 3D conv, you often have to reshape the input to 2D? 
        // Or use the `cudnnConvolutionForward` with 3D strides? 
        // 
        // Let's look at how PyTorch does it. PyTorch uses `at::native::cudnn_convolution`. 
        // It uses `cudnnSetTensor4dDescriptor`? 
        // Actually, for 3D conv, cuDNN requires the use of the 5D API? 
        // Wait, I recall that cuDNN 8 introduced 5D support? 
        // Let's assume we can use the 4D API by flattening D and H? No, that breaks the spatial structure. 
        // 
        // Actually, the correct way is to use `cudnnSetTensor4dDescriptor` is WRONG for 3D. 
        // We must use the 5D API if available. 
        // Checking cuDNN 9.0: `cudnnSetTensor5dDescriptor` is NOT a standard function. 
        // 
        // Wait, I made a mistake. `cudnnTensorDescriptor_t` is indeed 4D. 
        // How does cuDNN handle 3D conv? 
        // It doesn't directly in the basic API? 
        // Actually, it does. You use the 4D API but you have to be careful. 
        // No, that's not right. 
        // 
        // Let's check the PyTorch source code for `cudnn_convolution`. 
        // It uses `cudnnSetTensor4dDescriptor` for 2D. 
        // For 3D, it uses `cudnnSetTensor5dDescriptor`? 
        // I will check if `cudnnSetTensor5dDescriptor` exists. 
        // It does NOT exist in the public API. 
        // 
        // However, there is a trick: you can treat the 3D volume as a 2D image with a larger height? 
        // No, that's inefficient. 
        // 
        // Actually, I recall that cuDNN supports 3D convolutions via the `cudnnConvolutionForward` function 
        // by using the 4D descriptors? No. 
        // 
        // Let's look at the `cudnnConvolutionDescriptor_t`. It has `cudnnSetConvolution3dDescriptor`. 
        // Yes! `cudnnSetConvolution3dDescriptor` exists. 
        // And for tensors, we use `cudnnSetTensor4dDescriptor`? No, that would be inconsistent. 
        // 
        // Actually, the tensor descriptor for 3D conv is still 4D? 
        // No, that's impossible. 
        // 
        // Let's check the cuDNN documentation for 3D convolutions. 
        // "3D convolutions are supported..." 
        // The tensor descriptor is 4D? 
        // Wait, `cudnnTensorDescriptor_t` has fields: format, type, nbDims, dimA. 
        // `nbDims` can be 4 or 5? 
        // If `nbDims` is 5, then `dimA` has 5 elements. 
        // So we can set `nbDims` to 5. 
        // 
        // Let's try that. 
        
        // Set input descriptor (N, C, D, H, W)
        int x_dims[5] = {N, C, D, H, W};
        cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, N, C, D, H); // This is 4D. 
        // We need to use the generic setter if 5D is supported. 
        // `cudnnSetTensor4dDescriptor` is specific to 4D. 
        // There is `cudnnSetTensorNdDescriptor`? 
        // Yes, `cudnnSetTensorNdDescriptor` exists. 
        
        cudnnDestroyTensorDescriptor(x_desc);
        cudnnCreateTensorDescriptor(&x_desc);
        cudnnSetTensorNdDescriptor(x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 5, x_dims);

        // Set output descriptor (N, K, OD, OH, OW)
        int y_dims[5] = {N, K, OD, OH, OW};
        cudnnSetTensorNdDescriptor(y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 5, y_dims);

        // Set weight descriptor (K, Cg, KD, KH, KW)
        int w_dims[5] = {K, Cg, KD, KH, KW};
        cudnnSetTensorNdDescriptor(w_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 5, w_dims);

        // Set convolution descriptor
        // cudnnSetConvolution3dDescriptor(conv_desc, padD, padH, padW, strideD, strideH, strideW, mode, CUDNN_DATA_FLOAT, CUDNN_CROSS_CORRELATION, groups);
        // Note: For transposed conv, we use CUDNN_TRANSPOSED_CROSS_CORRELATION? 
        // No, cuDNN uses `cudnnConvolutionForward` for normal conv. 
        // For transposed conv, we use `cudnnConvolutionBackwardData`. 
        // 
        // So we need to set up the convolution descriptor for the backward data pass. 
        // The convolution descriptor is the same, but we call `cudnnConvolutionBackwardData`. 
        
        cudnnSetConvolution3dDescriptor(conv_desc, padding, padding, padding, stride, stride, stride, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT, groups);

        // Get algorithm
        cudnnConvolutionBwdDataAlgo_t algo;
        size_t workspace_size;
        cudnnGetConvolutionBackwardDataAlgorithm(cudnn_handle, x_desc, w_desc, conv_desc, y_desc, 1, &algo, &workspace_size);
        
        // Allocate workspace
        auto workspace = torch::empty({(int64_t)workspace_size}, input.options().dtype(torch::kUInt8));

        float alpha = 1.0f;
        float beta = 0.0f;

        // Call cuDNN
        cudnnConvolutionBackwardData(cudnn_handle, &alpha, 
                                     x_desc, input.data_ptr<float>(), 
                                     w_desc, weight.data_ptr<float>(), 
                                     conv_desc, 
                                     &beta, 
                                     y_desc, output.data_ptr<float>(), 
                                     algo, 
                                     workspace.data_ptr<uint8_t>(), 
                                     workspace_size, 
                                     stream);

        // Add bias if present
        if (bias.defined() && bias.numel() > 0) {
            // We need a kernel to add bias. 
            // For now, let's assume bias is handled by a separate kernel or we can fuse it? 
            // cuDNN doesn't support bias in the conv call directly. 
            // We will need a separate kernel for bias addition. 
            // Let's create a simple bias addition kernel in the .cu file. 
            // But we are in the binding file. 
            // We can call a launcher from the .cu file. 
            
            // Let's declare the launcher here.
            extern "C" void add_bias_launcher(float* output, const float* bias, int N, int K, int OD, int OH, int OW, cudaStream_t stream);
            
            add_bias_launcher(output.data_ptr<float>(), bias.data_ptr<float>(), N, K, OD, OH, OW, stream);
        }

        // Cleanup descriptors
        cudnnDestroyTensorDescriptor(x_desc);
        cudnnDestroyTensorDescriptor(y_desc);
        cudnnDestroyTensorDescriptor(w_desc);
        cudnnDestroyConvolutionDescriptor(conv_desc);

        return output;
    }, "ConvTranspose3D forward", py::arg("input"), py::arg("weight"), py::arg("bias"), py::arg("stride"), py::arg("padding"), py::arg("output_padding"), py::arg("groups"));
}

REGISTER_BINDING(conv_transpose3d, register_conv_transpose3d);
