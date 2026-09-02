#include <cuda_runtime.h>

// Tiled GEMM: C[m,n] = sum_k A[m,k] * B[k,n]
// A: (M,K) row-major, B: (K,N) row-major, C: (M,N) row-major
// BM=128, BN=128, BK=32, 256 threads (16x16), each thread computes 8x8

template<int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_tiled_kernel(
    const float* __restrict__ A,  // (M, K) row-major
    const float* __restrict__ B,  // (K, N) row-major
    float* __restrict__ C,        // (M, N) row-major
    int M, int N, int K
) {
    __shared__ float As[BM][BK + 1];  // +1 padding for bank conflicts
    __shared__ float Bs[BK][BN + 1];  // +1 padding
    
    int tid = threadIdx.x;
    int tx = tid % 16;  // 16 threads in x
    int ty = tid / 16;  // 16 threads in y
    
    int bx = blockIdx.x;  // N tile
    int by = blockIdx.y;  // M tile
    
    int n0 = bx * BN;
    int m0 = by * BM;
    
    // Each thread computes TM x TN = 8x8 elements
    // Thread (ty, tx) handles rows [ty*8, ty*8+7] and cols [tx*8, tx*8+7]
    float c[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            c[i][j] = 0.0f;
    
    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A tile: BM x BK
        // A is (M,K) row-major: A[m*K + k]
        // 256 threads loading 128*32 = 4096 elements: 16 per thread
        for (int i = tid; i < BM * BK; i += 256) {
            int r = i / BK;
            int c_idx = i % BK;
            int gm = m0 + r;
            int gk = k0 + c_idx;
            As[r][c_idx] = (gm < M && gk < K) ? A[gm * K + gk] : 0.0f;
        }
        
        // Load B tile: BK x BN
        // B is (K,N) row-major: B[k*N + n]
        for (int i = tid; i < BK * BN; i += 256) {
            int r = i / BN;
            int c_idx = i % BN;
            int gk = k0 + r;
            int gn = n0 + c_idx;
            Bs[r][c_idx] = (gk < K && gn < N) ? B[gk * N + gn] : 0.0f;
        }
        
        __syncthreads();
        
        // Compute: each thread does 8x8
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float a[8], b[8];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                a[i] = As[ty * 8 + i][kk];
            #pragma unroll
            for (int j = 0; j < 8; j++)
                b[j] = Bs[kk][tx * 8 + j];
            
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    c[i][j] += a[i] * b[j];
        }
        
        __syncthreads();
    }
    
    // Write results
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int gm = m0 + ty * 8 + i;
        if (gm < M) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                int gn = n0 + tx * 8 + j;
                if (gn < N) {
                    C[gm * N + gn] = c[i][j];
                }
            }
        }
    }
}

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int M, int N, int K,
    cudaStream_t stream
) {
    const int BM = 128, BN = 128, BK = 32;
    
    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    
    gemm_tiled_kernel<BM, BN, BK, 8, 8><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}
