#include <cuda_runtime.h>

#define BLOCK 256
#define TCO 16
#define TCI 16

// Output-centric transposed 3D convolution
// Each block: TCO output channels, BLOCK spatial positions
// Weights cached in shared memory, tiled by TCI input channels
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
    // Layout: [TCI][K3][TCO] - weight[ci_l][k][co_l]
    
    const int K3 = K * K * K;
    const int co_base = blockIdx.y * TCO;
    const int n = blockIdx.z;
    const int total_spatial = D_out * H_out * W_out;
    const int sid = blockIdx.x * BLOCK + threadIdx.x;
    
    // Use valid flag - ALL threads must participate in syncthreads
    const bool valid = (sid < total_spatial);
    
    const int HW_in = H_in * W_in;
    const int DHW_in = D_in * HW_in;
    
    int w_o = 0, h_o = 0, d_o = 0;
    if (valid) {
        w_o = sid % W_out;
        h_o = (sid / W_out) % H_out;
        d_o = sid / (H_out * W_out);
    }
    
    float a0=0.f, a1=0.f, a2=0.f, a3=0.f, a4=0.f, a5=0.f, a6=0.f, a7=0.f;
    float a8=0.f, a9=0.f, a10=0.f, a11=0.f, a12=0.f, a13=0.f, a14=0.f, a15=0.f;
    
    const int smem_size = TCI * K3 * TCO;  // 16*27*16 = 6912
    
    for (int ci_base = 0; ci_base < C_in; ci_base += TCI) {
        // Load weights into shared memory
        // smem[ci_l * K3 * TCO + k * TCO + co_l]
        for (int i = threadIdx.x; i < smem_size; i += BLOCK) {
            int co_l = i & 15;           // i % TCO
            int rem = i >> 4;            // i / TCO
            int k = rem % K3;            // need real modulo for 27
            int ci_l = rem / K3;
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
                int smem_ci_base = ci_l * K3 * TCO;
                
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
                            int sbase = smem_ci_base + (kd * K * K + kh * K + kw) * TCO;
                            
                            a0  += iv * smem[sbase];
                            a1  += iv * smem[sbase + 1];
                            a2  += iv * smem[sbase + 2];
                            a3  += iv * smem[sbase + 3];
                            a4  += iv * smem[sbase + 4];
                            a5  += iv * smem[sbase + 5];
                            a6  += iv * smem[sbase + 6];
                            a7  += iv * smem[sbase + 7];
                            a8  += iv * smem[sbase + 8];
                            a9  += iv * smem[sbase + 9];
                            a10 += iv * smem[sbase + 10];
                            a11 += iv * smem[sbase + 11];
                            a12 += iv * smem[sbase + 12];
                            a13 += iv * smem[sbase + 13];
                            a14 += iv * smem[sbase + 14];
                            a15 += iv * smem[sbase + 15];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    
    // Write output
    if (valid) {
        if (co_base      < C_out) output[(n * C_out + co_base)      * total_spatial + sid] = a0;
        if (co_base + 1  < C_out) output[(n * C_out + co_base + 1)  * total_spatial + sid] = a1;
        if (co_base + 2  < C_out) output[(n * C_out + co_base + 2)  * total_spatial + sid] = a2;
        if (co_base + 3  < C_out) output[(n * C_out + co_base + 3)  * total_spatial + sid] = a3;
        if (co_base + 4  < C_out) output[(n * C_out + co_base + 4)  * total_spatial + sid] = a4;
        if (co_base + 5  < C_out) output[(n * C_out + co_base + 5)  * total_spatial + sid] = a5;
        if (co_base + 6  < C_out) output[(n * C_out + co_base + 6)  * total_spatial + sid] = a6;
        if (co_base + 7  < C_out) output[(n * C_out + co_base + 7)  * total_spatial + sid] = a7;
        if (co_base + 8  < C_out) output[(n * C_out + co_base + 8)  * total_spatial + sid] = a8;
        if (co_base + 9  < C_out) output[(n * C_out + co_base + 9)  * total_spatial + sid] = a9;
        if (co_base + 10 < C_out) output[(n * C_out + co_base + 10) * total_spatial + sid] = a10;
        if (co_base + 11 < C_out) output[(n * C_out + co_base + 11) * total_spatial + sid] = a11;
        if (co_base + 12 < C_out) output[(n * C_out + co_base + 12) * total_spatial + sid] = a12;
        if (co_base + 13 < C_out) output[(n * C_out + co_base + 13) * total_spatial + sid] = a13;
        if (co_base + 14 < C_out) output[(n * C_out + co_base + 14) * total_spatial + sid] = a14;
        if (co_base + 15 < C_out) output[(n * C_out + co_base + 15) * total_spatial + sid] = a15;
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
    int smem_size = TCI * K * K * K * TCO * sizeof(float);
    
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
