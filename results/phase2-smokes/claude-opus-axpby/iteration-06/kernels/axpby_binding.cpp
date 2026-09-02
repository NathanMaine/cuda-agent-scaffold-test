#include <torch/types.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include "../binding_registry.h"

extern "C" void axpby_launcher(
    float* output,
    const float* a,
    const float* b,
    float alpha,
    int n,
    cudaStream_t stream
);

static float* s_a = nullptr;
static float* s_b = nullptr;
static float* s_out = nullptr;
static cudaGraph_t s_graph = nullptr;
static cudaGraphExec_t s_graphExec = nullptr;
static bool s_initialized = false;
static int s_n = 0;

torch::Tensor axpby_forward(torch::Tensor a, torch::Tensor b, float alpha) {
    int n = a.numel();
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    
    if (!s_initialized || n != s_n) {
        s_n = n;
        size_t bytes = n * sizeof(float);
        
        // Free old resources
        if (s_a) cudaFree(s_a);
        if (s_b) cudaFree(s_b);
        if (s_out) cudaFree(s_out);
        if (s_graphExec) cudaGraphExecDestroy(s_graphExec);
        if (s_graph) cudaGraphDestroy(s_graph);
        
        // Allocate static buffers
        cudaMalloc(&s_a, bytes);
        cudaMalloc(&s_b, bytes);
        cudaMalloc(&s_out, bytes);
        
        // Capture graph
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        axpby_launcher(s_out, s_a, s_b, alpha, n, stream);
        cudaStreamEndCapture(stream, &s_graph);
        cudaGraphInstantiate(&s_graphExec, s_graph, 0);
        
        s_initialized = true;
    }
    
    size_t bytes = n * sizeof(float);
    // Copy inputs to static buffers
    cudaMemcpyAsync(s_a, a.data_ptr<float>(), bytes, cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(s_b, b.data_ptr<float>(), bytes, cudaMemcpyDeviceToDevice, stream);
    
    // Replay graph
    cudaGraphLaunch(s_graphExec, stream);
    
    // Wrap output in tensor (no copy, just a view)
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(a.device());
    return torch::from_blob(s_out, a.sizes(), options);
}

void register_axpby(pybind11::module& m) {
    m.def("axpby_forward", &axpby_forward, "AXPBY forward",
          py::arg("a"), py::arg("b"), py::arg("alpha"));
}

REGISTER_BINDING(axpby, register_axpby);
