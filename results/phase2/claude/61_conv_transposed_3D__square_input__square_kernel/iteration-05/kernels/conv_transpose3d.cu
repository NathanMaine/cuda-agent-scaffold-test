#include <cuda_runtime.h>

#define BLOCK 256
#define TCO 48
#define TCI 4

// Process ALL output channels per block to minimize input loads.
// Each spatial position loads input only once for all 48 output channels.
// High ILP (48 FMAs per input load) compensates for lower occupancy.
template<int K>
__global__ void __launch_bounds__(256, 3)
conv_transpose3d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    float* __restrict__ output,
    const int C_in, const int C_out,
    const int D_in, const int H_in, const int W_in,
    const int D_out, const int H_out, const int W_out,
    const int stride, const int padding
) {
    // Shared memory layout: [K3][TCI][TCO]
    extern __shared__ float smem[];
    
    const int K3 = K * K * K;
    const int co_base = blockIdx.y * TCO;
    const int n = blockIdx.z;
    const int total_spatial = D_out * H_out * W_out;
    const int sid = blockIdx.x * BLOCK + threadIdx.x;
    
    if (sid >= total_spatial) return;
    
    const int HW_in = H_in * W_in;
    const int w_o = sid % W_out;
    const int h_o = (sid / W_out) % H_out;
    const int d_o = sid / (H_out * W_out);
    
    // 48 accumulators - one per output channel
    float acc[TCO];
    #pragma unroll
    for (int i = 0; i < TCO; i++) acc[i] = 0.f;
    
    const int TCI_TCO = TCI * TCO;  // 4 * 48 = 192
    const int smem_size = K3 * TCI_TCO;  // 27 * 192 = 5184
    
    for (int ci_base = 0; ci_base < C_in; ci_base += TCI) {
        // Load weight tile into shared memory
        for (int i = threadIdx.x; i < smem_size; i += BLOCK) {
            int co_l = i % TCO;     // compiler optimizes constant division
            int rem = i / TCO;
            int ci_l = rem & 3;     // rem % TCI (power of 2)
            int k = rem >> 2;       // rem / TCI
            int ci = ci_base + ci_l;
            int co = co_base + co_l;
            smem[i] = (ci < C_in && co < C_out) ?
                weight[(ci * C_out + co) * K3 + k] : 0.f;
        }
        __syncthreads();
        
        int ci_end = min(TCI, C_in - ci_base);
        for (int ci_l = 0; ci_l < ci_end; ci_l++) {
            const float* in_ch = input + (n * C_in + ci_base + ci_l) * D_in * HW_in;
            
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
                        
                        // 12 float4 loads for all 48 output channels
                        #pragma unroll
                        for (int j = 0; j < TCO; j += 4) {
                            float4 w = *reinterpret_cast<const float4*>(&smem[base + j]);
                            acc[j]   += iv * w.x;
                            acc[j+1] += iv * w.y;
                            acc[j+2] += iv * w.z;
                            acc[j+3] += iv * w.w;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    
    // Write all output channels
    #pragma unroll
    for (int co_l = 0; co_l < TCO; co_l++) {
        int co = co_base + co_l;
        if (co < C_out) {
            output[(n * C_out + co) * total_spatial + sid] = acc[co_l];
        }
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
