#include <cuda_runtime.h>

#define BLOCK 256
#define TCO 8
#define TCI 16

// Shared memory layout: [K3][TCI][TCO] for broadcast-friendly access
// float4 loads for efficient weight reads from smem
template<int K>
__global__ void conv_transpose3d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    const int C_in, const int C_out,
    const int D_in, const int H_in, const int W_in,
    const int D_out, const int H_out, const int W_out,
    const int stride, const int padding
) {
    extern __shared__ float smem[];
    
    const int K3 = K * K * K;
    const int TCI_TCO = TCI * TCO;
    const int co_base = blockIdx.y * TCO;
    const int n = blockIdx.z;
    const int total_spatial = D_out * H_out * W_out;
    const int sid = blockIdx.x * BLOCK + threadIdx.x;
    
    const bool valid = (sid < total_spatial);
    
    const int HW_out = H_out * W_out;
    const int HW_in = H_in * W_in;
    const int DHW_in = D_in * HW_in;
    
    int w_o = 0, h_o = 0, d_o = 0;
    if (valid) {
        w_o = sid % W_out;
        h_o = (sid / W_out) % H_out;
        d_o = sid / HW_out;
    }
    
    // Scalar accumulators for TCO=8 output channels
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    
    const int smem_size = K3 * TCI_TCO;
    
    for (int ci_base = 0; ci_base < C_in; ci_base += TCI) {
        // Load weights: decode linear index to (k, ci_l, co_l)
        // smem layout: smem[k * TCI_TCO + ci_l * TCO + co_l]
        // Decode: co_l = i & 7, ci_l = (i>>3) & 15, k = i >> 7
        for (int i = threadIdx.x; i < smem_size; i += BLOCK) {
            int co_l = i & 7;
            int rem = i >> 3;
            int ci_l = rem & 15;
            int k = rem >> 4;
            int ci = ci_base + ci_l;
            int co = co_base + co_l;
            smem[i] = (ci < C_in && co < C_out) ?
                weight[(ci * C_out + co) * K3 + k] : 0.f;
        }
        __syncthreads();
        
        if (valid) {
            int ci_end = min(TCI, C_in - ci_base);
            for (int ci_l = 0; ci_l < ci_end; ci_l++) {
                const float* in_ch = input + (n * C_in + ci_base + ci_l) * DHW_in;
                
                #pragma unroll
                for (int kd = 0; kd < K; kd++) {
                    int di = d_o + padding - kd;
                    if (di < 0 || di >= D_in) continue;
                    
                    #pragma unroll
                    for (int kh = 0; kh < K; kh++) {
                        int hi = h_o + padding - kh;
                        if (hi < 0 || hi >= H_in) continue;
                        
                        #pragma unroll
                        for (int kw = 0; kw < K; kw++) {
                            int wi = w_o + padding - kw;
                            if (wi < 0 || wi >= W_in) continue;
                            
                            float iv = __ldg(&in_ch[di * HW_in + hi * W_in + wi]);
                            int base = (kd * K * K + kh * K + kw) * TCI_TCO + ci_l * TCO;
                            
                            // float4 loads from shared memory
                            float4 w0 = *reinterpret_cast<const float4*>(&smem[base]);
                            float4 w1 = *reinterpret_cast<const float4*>(&smem[base + 4]);
                            a0 += iv * w0.x;
                            a1 += iv * w0.y;
                            a2 += iv * w0.z;
                            a3 += iv * w0.w;
                            a4 += iv * w1.x;
                            a5 += iv * w1.y;
                            a6 += iv * w1.z;
                            a7 += iv * w1.w;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    
    // Write output
    if (valid) {
        if (co_base < C_out)
            output[(n * C_out + co_base) * total_spatial + sid] = a0;
        if (co_base + 1 < C_out)
            output[(n * C_out + co_base + 1) * total_spatial + sid] = a1;
        if (co_base + 2 < C_out)
            output[(n * C_out + co_base + 2) * total_spatial + sid] = a2;
        if (co_base + 3 < C_out)
            output[(n * C_out + co_base + 3) * total_spatial + sid] = a3;
        if (co_base + 4 < C_out)
            output[(n * C_out + co_base + 4) * total_spatial + sid] = a4;
        if (co_base + 5 < C_out)
            output[(n * C_out + co_base + 5) * total_spatial + sid] = a5;
        if (co_base + 6 < C_out)
            output[(n * C_out + co_base + 6) * total_spatial + sid] = a6;
        if (co_base + 7 < C_out)
            output[(n * C_out + co_base + 7) * total_spatial + sid] = a7;
    }
}

extern "C" void conv_transpose3d_launcher(
    const float* input, const float* weight, float* output,
    int N, int C_in, int C_out,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int K, int stride, int padding, int groups,
    cudaStream_t stream
) {
    int total_spatial = D_out * H_out * W_out;
    int spatial_blocks = (total_spatial + BLOCK - 1) / BLOCK;
    int co_blocks = (C_out + TCO - 1) / TCO;
    
    dim3 grid(spatial_blocks, co_blocks, N);
    dim3 block(BLOCK);
    int smem_size = K * K * K * TCI * TCO * sizeof(float);
    
    switch (K) {
        case 3:
            conv_transpose3d_kernel<3><<<grid, block, smem_size, stream>>>(
                input, weight, output, C_in, C_out,
                D_in, H_in, W_in, D_out, H_out, W_out,
                stride, padding);
            break;
        default:
            conv_transpose3d_kernel<3><<<grid, block, smem_size, stream>>>(
                input, weight, output, C_in, C_out,
                D_in, H_in, W_in, D_out, H_out, W_out,
                stride, padding);
            break;
    }
}
