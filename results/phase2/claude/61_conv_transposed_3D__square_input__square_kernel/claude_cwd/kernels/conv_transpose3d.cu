#include <cuda_runtime.h>

#define BLOCK 256
#define TCO 16
#define TCI 8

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
    const int smem_size = TCI * K3 * TCO;

    const int co_base = blockIdx.y * TCO;
    const int n = blockIdx.z;

    const int total_spatial = D_out * H_out * W_out;
    const int sid = blockIdx.x * BLOCK + threadIdx.x;
    const bool valid = (sid < total_spatial);

    int od = 0, oh = 0, ow = 0;
    if (valid) {
        od = sid / (H_out * W_out);
        int rem = sid % (H_out * W_out);
        oh = rem / W_out;
        ow = rem % W_out;
    }

    float acc[TCO];
    #pragma unroll
    for (int i = 0; i < TCO; i++) acc[i] = 0.0f;

    for (int ci_base = 0; ci_base < C_in; ci_base += TCI) {
        __syncthreads();
        for (int i = threadIdx.x; i < smem_size; i += BLOCK) {
            int co_l = i % TCO;
            int rem2 = i / TCO;
            int k = rem2 % K3;
            int ci_l = rem2 / K3;

            int ci = ci_base + ci_l;
            int co = co_base + co_l;

            int kd = k / (K * K);
            int krem = k % (K * K);
            int kh = krem / K;
            int kw = krem % K;

            if (ci < C_in && co < C_out) {
                smem[i] = weight[((ci * C_out + co) * K + kd) * K * K + kh * K + kw];
            } else {
                smem[i] = 0.0f;
            }
        }
        __syncthreads();

        if (valid) {
            int ci_end = min(TCI, C_in - ci_base);
            for (int ci_l = 0; ci_l < ci_end; ci_l++) {
                int ci = ci_base + ci_l;

                #pragma unroll
                for (int kd = 0; kd < K; kd++) {
                    int id_shifted = od + padding - kd;
                    if (id_shifted % stride != 0) continue;
                    int id = id_shifted / stride;
                    if (id < 0 || id >= D_in) continue;

                    #pragma unroll
                    for (int kh = 0; kh < K; kh++) {
                        int ih_shifted = oh + padding - kh;
                        if (ih_shifted % stride != 0) continue;
                        int ih = ih_shifted / stride;
                        if (ih < 0 || ih >= H_in) continue;

                        #pragma unroll
                        for (int kw = 0; kw < K; kw++) {
                            int iw_shifted = ow + padding - kw;
                            if (iw_shifted % stride != 0) continue;
                            int iw = iw_shifted / stride;
                            if (iw < 0 || iw >= W_in) continue;

                            float inp_val = input[((n * C_in + ci) * D_in + id) * H_in * W_in + ih * W_in + iw];
                            int k_idx = kd * K * K + kh * K + kw;
                            int smem_base = (ci_l * K3 + k_idx) * TCO;

                            #pragma unroll
                            for (int co_l = 0; co_l < TCO; co_l++) {
                                acc[co_l] += inp_val * smem[smem_base + co_l];
                            }
                        }
                    }
                }
            }
        }
    }

    if (valid) {
        for (int co_l = 0; co_l < TCO; co_l++) {
            int co = co_base + co_l;
            if (co < C_out) {
                output[((n * C_out + co) * D_out + od) * H_out * W_out + oh * W_out + ow] = acc[co_l];
            }
        }
    }
}

extern "C" void conv_transpose3d_launcher(
    const float* input, const float* weight, float* output,
    int N, int C_in, int C_out,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int K, int stride, int padding,
    cudaStream_t stream
) {
    int total_spatial = D_out * H_out * W_out;
    int grid_x = (total_spatial + BLOCK - 1) / BLOCK;
    int grid_y = (C_out + TCO - 1) / TCO;

    dim3 grid(grid_x, grid_y, N);
    dim3 block(BLOCK);

    int smem_bytes = TCI * K * K * K * TCO * sizeof(float);

    conv_transpose3d_kernel<3><<<grid, block, smem_bytes, stream>>>(
        input, weight, output,
        C_in, C_out,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        stride, padding
    );
}
