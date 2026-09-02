#include <cuda_runtime.h>

#define BLOCK_SIZE 256
#define TILE_CO 16
#define TILE_CI 8

// Output-centric transposed 3D convolution with shared memory weight caching
// Each block handles TILE_CO output channels across BLOCK_SIZE spatial positions
// Weights tiled in shared memory: [TILE_CI, K3, TILE_CO] for bank-conflict-free access
template<int K>
__global__ void conv_transpose3d_kernel(
    const float* __restrict__ input,    // [N, C_in, D_in, H_in, W_in]
    const float* __restrict__ weight,   // [C_in, C_out, K, K, K]
    float* __restrict__ output,         // [N, C_out, D_out, H_out, W_out]
    const int C_in, const int C_out,
    const int D_in, const int H_in, const int W_in,
    const int D_out, const int H_out, const int W_out,
    const int stride, const int padding
) {
    extern __shared__ float smem[];
    
    const int K3 = K * K * K;
    const int co_base = blockIdx.y * TILE_CO;
    const int n = blockIdx.z;
    const int total_spatial = D_out * H_out * W_out;
    const int spatial_idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    
    bool valid = (spatial_idx < total_spatial);
    int w_o = 0, h_o = 0, d_o = 0;
    if (valid) {
        w_o = spatial_idx % W_out;
        h_o = (spatial_idx / W_out) % H_out;
        d_o = spatial_idx / (W_out * H_out);
    }
    
    float acc[TILE_CO];
    #pragma unroll
    for (int i = 0; i < TILE_CO; i++) acc[i] = 0.f;
    
    const int smem_tile_size = TILE_CI * K3 * TILE_CO;
    const int HW_in = H_in * W_in;
    const int DHW_in = D_in * HW_in;
    
    for (int ci_base = 0; ci_base < C_in; ci_base += TILE_CI) {
        // Cooperatively load weight tile: layout [ci_local, k, co_local]
        for (int i = threadIdx.x; i < smem_tile_size; i += BLOCK_SIZE) {
            int co_local = i % TILE_CO;
            int rem = i / TILE_CO;
            int k = rem % K3;
            int ci_local = rem / K3;
            int ci = ci_base + ci_local;
            int co = co_base + co_local;
            smem[i] = (ci < C_in && co < C_out) ?
                weight[(ci * C_out + co) * K3 + k] : 0.f;
        }
        __syncthreads();
        
        if (valid) {
            int ci_end = min(TILE_CI, C_in - ci_base);
            for (int ci_l = 0; ci_l < ci_end; ci_l++) {
                int ci = ci_base + ci_l;
                const float* in_ptr = input + (n * C_in + ci) * DHW_in;
                
                #pragma unroll
                for (int kd = 0; kd < K; kd++) {
                    int d_tmp = d_o + padding - kd;
                    if (d_tmp < 0) continue;
                    if (stride > 1) { if (d_tmp % stride != 0) continue; d_tmp /= stride; }
                    if (d_tmp >= D_in) continue;
                    
                    #pragma unroll
                    for (int kh = 0; kh < K; kh++) {
                        int h_tmp = h_o + padding - kh;
                        if (h_tmp < 0) continue;
                        if (stride > 1) { if (h_tmp % stride != 0) continue; h_tmp /= stride; }
                        if (h_tmp >= H_in) continue;
                        
                        #pragma unroll
                        for (int kw = 0; kw < K; kw++) {
                            int w_tmp = w_o + padding - kw;
                            if (w_tmp < 0) continue;
                            if (stride > 1) { if (w_tmp % stride != 0) continue; w_tmp /= stride; }
                            if (w_tmp >= W_in) continue;
                            
                            float iv = __ldg(&in_ptr[d_tmp * HW_in + h_tmp * W_in + w_tmp]);
                            int kidx = kd * K * K + kh * K + kw;
                            int smem_base = (ci_l * K3 + kidx) * TILE_CO;
                            
                            #pragma unroll
                            for (int co_l = 0; co_l < TILE_CO; co_l++) {
                                acc[co_l] += iv * smem[smem_base + co_l];
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    
    // Write results
    if (valid) {
        #pragma unroll
        for (int co_l = 0; co_l < TILE_CO; co_l++) {
            int co = co_base + co_l;
            if (co < C_out) {
                output[(n * C_out + co) * total_spatial + spatial_idx] = acc[co_l];
            }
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
    int spatial_blocks = (total_spatial + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int co_blocks = (C_out + TILE_CO - 1) / TILE_CO;
    
    dim3 grid(spatial_blocks, co_blocks, N);
    dim3 block(BLOCK_SIZE);
    int smem_size = TILE_CI * K * K * K * TILE_CO * sizeof(float);
    
    switch (K) {
        case 3:
            conv_transpose3d_kernel<3><<<grid, block, smem_size, stream>>>(
                input, weight, output, C_in, C_out,
                D_in, H_in, W_in, D_out, H_out, W_out,
                stride, padding);
            break;
        case 5:
            conv_transpose3d_kernel<5><<<grid, block, smem_size, stream>>>(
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
