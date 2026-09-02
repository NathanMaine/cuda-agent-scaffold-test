#include <cuda_runtime.h>

// Custom tiled GEMM kernel
// C[b,i,j,k] = sum_l A[b,i,j,l] * B[l,k]
// A: (b*i*j, l) row-major, B: (l, k) row-major, C: (b*i*j, k) row-major
// We compute C_rowmajor = A_rowmajor * B_rowmajor
// Each thread computes one element of C
// Block: 32x32 threads, tile: 32x32 output, loop over l in chunks of 32

template<int BM, int BN, int BK, int TM, int TN>
__global__ void gemm_kernel(
    const float* __restrict__ A,  // (M, K) row-major, M = b*i*j, K = l
    const float* __restrict__ B,  // (K, N) row-major, K = l, N = k
    float* __restrict__ C,        // (M, N) row-major
    int M, int N, int K
) {
    // Shared memory tiles
    __shared__ float As[TM][BK + 1];  // +1 to avoid bank conflicts
    __shared__ float Bs[BK][TN + 1];  // +1 to avoid bank conflicts
    
    int tid = threadIdx.x;
    int bx = blockIdx.x;  // tile column (N direction)
    int by = blockIdx.y;  // tile row (M direction)
    
    // Each thread computes a TM/TM x TN/TN sub-tile? No, let's do 1 element per thread
    // Actually with 32x32 block, each thread does 1 element
    // Block computes BM x BN tile
    
    int tx = tid % 32;
    int ty = tid / 32;
    
    // This thread computes C[by*BM + ty, bx*BN + tx] if BM=32, BN=32
    // But we need BM*BN = 32*32 = 1024 threads? No, 32x32 = 1024 threads
    // Let's use 256 threads (16x16) and each thread computes 2x2 elements
    
    // Actually let me reconsider. Use 256 threads, each computing 4 elements (2x2)
    // Block tile: 32x32, so 16x16 threads, each does 2x2
    
    // Let me use a simpler approach: 256 threads, block tile 32x32
    // Each thread computes 4 elements (2 rows x 2 cols)
    
    int row0 = by * BM + (tid / 16) * 2;  // 16 cols of thread groups
    int col0 = bx * BN + (tid % 16) * 2;
    
    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    
    for (int k = 0; k < K; k += BK) {
        // Load A tile: BM x BK
        // A is (M, K) row-major
        // Thread loads elements for As[ty][tx]
        for (int i = tid; i < BM * BK; i += 256) {
            int r = i / BK;
            int c = i % BK;
            int global_r = by * BM + r;
            int global_c = k + c;
            As[r][c] = (global_r < M && global_c < K) ? A[global_r * K + global_c] : 0.0f;
        }
        
        // Load B tile: BK x BN
        // B is (K, N) row-major
        for (int i = tid; i < BK * BN; i += 256) {
            int r = i / BN;
            int c = i % BN;
            int global_r = k + r;
            int global_c = bx * BN + c;
            Bs[r][c] = (global_r < K && global_c < N) ? B[global_r * N + global_c] : 0.0f;
        }
        
        __syncthreads();
        
        // Compute: each thread does 2x2
        for (int kk = 0; kk < BK; kk++) {
            float a0 = As[(tid / 16) * 2][kk];
            float a1 = As[(tid / 16) * 2 + 1][kk];
            float b0 = Bs[kk][(tid % 16) * 2];
            float b1 = Bs[kk][(tid % 16) * 2 + 1];
            
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }
        
        __syncthreads();
    }
    
    // Write results
    int r0 = by * BM + (tid / 16) * 2;
    int r1 = r0 + 1;
    int c0 = bx * BN + (tid % 16) * 2;
    int c1 = c0 + 1;
    
    if (r0 < M && c0 < N) C[r0 * N + c0] = c00;
    if (r0 < M && c1 < N) C[r0 * N + c1] = c01;
    if (r1 < M && c0 < N) C[r1 * N + c0] = c10;
    if (r1 < M && c1 < N) C[r1 * N + c1] = c11;
}

extern "C" void gemm_launcher(
    float* C,
    const float* A,
    const float* B,
    int M, int N, int K,
    cudaStream_t stream
) {
    // M = b*i*j = 1048576, N = k = 768, K = l = 256
    // Block: 256 threads, tile 32x32
    const int BM = 32, BN = 32, BK = 32;
    
    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    
    gemm_kernel<BM, BN, BK, 2, 2><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}
