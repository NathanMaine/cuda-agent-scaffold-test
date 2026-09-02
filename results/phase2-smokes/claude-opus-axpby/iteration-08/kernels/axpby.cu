#include <cuda_runtime.h>

__launch_bounds__(32, 1)
__global__ void axpby_f4_kernel(float4* __restrict__ out,
                                const float4* __restrict__ a,
                                const float4* __restrict__ b,
                                float alpha) {
    int tid = threadIdx.x;
    float4 av = __ldg(a + tid);
    float4 bv = __ldg(b + tid);
    float4 r;
    r.x = __fmaf_rn(alpha, av.x, bv.x);
    r.y = __fmaf_rn(alpha, av.y, bv.y);
    r.z = __fmaf_rn(alpha, av.z, bv.z);
    r.w = __fmaf_rn(alpha, av.w, bv.w);
    out[tid] = r;
}

extern "C" void axpby_launcher(
    float* out,
    const float* a,
    const float* b,
    float alpha,
    int n,
    cudaStream_t stream
) {
    int n4 = n / 4;
    axpby_f4_kernel<<<1, n4, 0, stream>>>(
        reinterpret_cast<float4*>(out),
        reinterpret_cast<const float4*>(a),
        reinterpret_cast<const float4*>(b),
        alpha
    );
}
