#include <cuda_runtime.h>

__global__ void elu_kernel_vec4(float4* __restrict__ output,
                                const float4* __restrict__ input,
                                float alpha, int n4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    
    // Process 2 float4s per iteration for instruction-level parallelism
    int i = idx;
    for (; i + stride < n4; i += stride * 2) {
        float4 in0 = __ldg(input + i);
        float4 in1 = __ldg(input + i + stride);
        
        float4 out0, out1;
        out0.x = in0.x > 0.0f ? in0.x : alpha * __expf(in0.x) - alpha;
        out0.y = in0.y > 0.0f ? in0.y : alpha * __expf(in0.y) - alpha;
        out0.z = in0.z > 0.0f ? in0.z : alpha * __expf(in0.z) - alpha;
        out0.w = in0.w > 0.0f ? in0.w : alpha * __expf(in0.w) - alpha;
        
        out1.x = in1.x > 0.0f ? in1.x : alpha * __expf(in1.x) - alpha;
        out1.y = in1.y > 0.0f ? in1.y : alpha * __expf(in1.y) - alpha;
        out1.z = in1.z > 0.0f ? in1.z : alpha * __expf(in1.z) - alpha;
        out1.w = in1.w > 0.0f ? in1.w : alpha * __expf(in1.w) - alpha;
        
        output[i] = out0;
        output[i + stride] = out1;
    }
    // Handle remainder
    for (; i < n4; i += stride) {
        float4 in = __ldg(input + i);
        float4 out;
        out.x = in.x > 0.0f ? in.x : alpha * __expf(in.x) - alpha;
        out.y = in.y > 0.0f ? in.y : alpha * __expf(in.y) - alpha;
        out.z = in.z > 0.0f ? in.z : alpha * __expf(in.z) - alpha;
        out.w = in.w > 0.0f ? in.w : alpha * __expf(in.w) - alpha;
        output[i] = out;
    }
}

extern "C" void elu_launcher(float* output, const float* input,
                              float alpha, int n, cudaStream_t stream) {
    int n4 = n / 4;
    const int block = 256;
    // Cap grid to ~1024 blocks to reduce scheduling overhead
    // Each thread processes many float4s via grid-stride loop
    int grid = min((n4 + block - 1) / block, 1024);
    elu_kernel_vec4<<<grid, block, 0, stream>>>(
        reinterpret_cast<float4*>(output),
        reinterpret_cast<const float4*>(input),
        alpha, n4);
}
