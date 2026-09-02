#include <cuda_runtime.h>

// Reverse cumulative sum along dim=1 for a 2D tensor
// out[i] = sum(input[i], input[i+1], ..., input[cols-1])
// = total_sum - sum(input[0], input[1], ..., input[i-1])

#define BLOCK_SIZE 1024

__global__ void reverse_cumsum_kernel(const float* __restrict__ input, float* __restrict__ output, int rows, int cols) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nthreads = BLOCK_SIZE;
    
    __shared__ float sdata[BLOCK_SIZE];
    __shared__ float s_prefix[BLOCK_SIZE];
    
    int elems_per_thread = cols / nthreads; // 32768/1024 = 32
    
    // Step 1: Each thread computes partial sum of its assigned elements
    float local_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        local_sum += input[row * cols + idx];
    }
    sdata[tid] = local_sum;
    __syncthreads();
    
    // Step 2: Compute exclusive prefix sum of partial sums
    // Simple approach: thread 0 starts, each thread adds previous
    // But this is sequential. Better: use a parallel scan.
    // 
    // Let's use a simple but correct parallel scan (Hillis-Steele style for exclusive scan):
    // Actually, let me just do a simple sequential scan since it's only 1024 elements
    // and it's guaranteed correct. Thread 0 does it all? No, that's too slow.
    // 
    // Let me use the standard Blelloch scan but verify it carefully.
    // 
    // Alternative: Use a warp-level scan + block-level scan approach.
    // 
    // Actually, the simplest correct approach: 
    // 1. Compute total sum via block reduction
    // 2. Compute inclusive prefix sum via a simple method
    // 3. out[i] = total - inclusive_prefix[i] + input[i] = total - (inclusive_prefix[i] - input[i])
    //    = total - sum(input[0..i-1])
    // 
    // Let me just compute the total sum first, then for each element compute
    // the sum of all elements before it using a different strategy.
    // 
    // New approach: 
    // 1. Block reduction to get total sum
    // 2. For the prefix sum, use a simple approach: each thread computes the sum
    //    of all elements in threads before it (using shared memory scan of partial sums)
    //    plus the sum of elements before its position within its own group.
    // 
    // Let me fix the Blelloch scan. The issue might be in the down-sweep.
    // 
    // Standard Blelloch exclusive scan:
    // Up-sweep:
    //   for s = 1, 2, 4, ..., n/2:
    //     if tid >= s: sdata[tid] += sdata[tid - s]
    // Down-sweep:
    //   sdata[n-1] = 0
    //   for s = n/2, n/4, ..., 1:
    //     if tid < s:
    //       temp = sdata[tid + s]
    //       sdata[tid + s] += sdata[tid]
    //       sdata[tid] = temp
    // 
    // This should give exclusive prefix sums. Let me trace through a small example.
    // n=4, initial: [a, b, c, d]
    // Up-sweep s=1: [a, a+b, c, c+d]
    // Up-sweep s=2: [a, a+b, a+b+c, a+b+c+d]
    // Total = a+b+c+d (at index 3)
    // Down-sweep: set sdata[3]=0: [a, a+b, a+b+c, 0]
    // s=2: tid=0: temp=sdata[2]=a+b+c, sdata[2]=a+b+c+a=a+b+c+a, sdata[0]=a+b+c
    //        tid=1: temp=sdata[3]=0, sdata[3]=0+(a+b)=a+b, sdata[1]=0
    //        Result: [a+b+c, 0, a+b+c+a, a+b]  -- this is wrong!
    // 
    // I see the issue. The down-sweep needs __syncthreads() between iterations but
    // also the operations within each iteration need to be careful.
    // 
    // Let me use a different, well-known correct implementation.
    // 
    // Actually, let me just use a much simpler approach that I know is correct:
    // Since we only have 1024 partial sums, I'll do a simple parallel prefix sum
    // using the "up-sweep then down-sweep" but with proper synchronization.
    // 
    // Let me try yet another approach: just compute the total, then for each element,
    // compute the sum of all elements before it by having each thread sum up the
    // partial sums of all threads before it. This is O(n) per thread but n=1024.
    // 
    // Even simpler: use a single thread to compute the prefix sums of the 1024 partial sums.
    // That's 1024 additions, which is fast.
    
    if (tid == 0) {
        float running = 0.0f;
        for (int i = 0; i < nthreads; i++) {
            s_prefix[i] = running;
            running += sdata[i];
        }
    }
    __syncthreads();
    
    float total = 0.0f;
    for (int i = 0; i < nthreads; i++) {
        total += sdata[i];
    }
    
    // Step 3: Each thread computes output for its elements
    float block_prefix = s_prefix[tid];
    float running_sum = 0.0f;
    for (int i = 0; i < elems_per_thread; i++) {
        int idx = tid + i * nthreads;
        float val = input[row * cols + idx];
        output[row * cols + idx] = total - block_prefix - running_sum;
        running_sum += val;
    }
}

extern "C" void reverse_cumsum_launcher(
    const float* input,
    float* output,
    int rows,
    int cols,
    int config,
    cudaStream_t stream
) {
    dim3 grid(rows);
    dim3 block(BLOCK_SIZE);
    
    reverse_cumsum_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
