#include <cuda_runtime.h>

template<int WARPS_PER_BLOCK>
__global__ void reverse_cumsum_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    int rows, int cols
) {
    int warp_id_in_block = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_BLOCK + warp_id_in_block;

    if (row >= rows) return;

    const float* row_in = input + (long long)row * cols;
    float* row_out = output + (long long)row * cols;

    const int ELEMS_PER_ITER = 128; // 32 lanes * 4 elements
    int num_iters = cols / ELEMS_PER_ITER;
    float carry = 0.0f;

    for (int iter = num_iters - 1; iter >= 0; iter--) {
        int base = iter * ELEMS_PER_ITER + lane * 4;

        // Vectorized load (float4, coalesced across warp)
        float4 loaded = *reinterpret_cast<const float4*>(row_in + base);
        float v0 = loaded.x, v1 = loaded.y, v2 = loaded.z, v3 = loaded.w;

        // Local suffix sum within lane's 4 elements (right to left)
        float s3 = v3;
        float s2 = v2 + s3;
        float s1 = v1 + s2;
        float s0 = v0 + s1;
        // s0 = lane total

        // Warp-level suffix scan of lane totals using __shfl_down
        float scan_val = s0;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_down_sync(0xffffffff, scan_val, offset);
            if (lane + offset < 32) scan_val += n;
        }
        // scan_val = sum of lane totals from this lane to lane 31

        // Contribution from lanes to the right (excluding this lane)
        float right_of_lane = scan_val - s0;
        float suffix_carry = right_of_lane + carry;

        s0 += suffix_carry;
        s1 += suffix_carry;
        s2 += suffix_carry;
        s3 += suffix_carry;

        // Vectorized store
        *reinterpret_cast<float4*>(row_out + base) = make_float4(s0, s1, s2, s3);

        // Update carry: total of this iteration = scan_val of lane 0
        float iter_total = __shfl_sync(0xffffffff, scan_val, 0);
        carry += iter_total;
    }

    // Handle remaining elements if cols not divisible by 128
    int remaining_start = num_iters * ELEMS_PER_ITER;
    if (remaining_start < cols) {
        for (int seg_start = cols - 32; seg_start >= remaining_start; seg_start -= 32) {
            int idx = seg_start + lane;
            float val = (idx < cols) ? row_in[idx] : 0.0f;

            float scan_val2 = val;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                float n = __shfl_down_sync(0xffffffff, scan_val2, offset);
                if (lane + offset < 32) scan_val2 += n;
            }

            if (idx < cols) {
                row_out[idx] = scan_val2 + carry;
            }

            float seg_total = __shfl_sync(0xffffffff, scan_val2, 0);
            carry += seg_total;
        }
    }
}

extern "C" void reverse_cumsum_launcher(
    float* output,
    const float* input,
    int rows,
    int cols,
    int config,
    cudaStream_t stream
) {
    switch (config) {
        case 0: {
            const int WPB = 4;
            int num_blocks = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<num_blocks, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        case 1: {
            const int WPB = 8;
            int num_blocks = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<num_blocks, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        case 2: {
            const int WPB = 16;
            int num_blocks = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<num_blocks, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        default: {
            const int WPB = 8;
            int num_blocks = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<num_blocks, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
    }
}
