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

    // 32 lanes * 8 elements = 256 elements per iteration
    const int ELEMS_PER_ITER = 256;
    int num_iters = cols / ELEMS_PER_ITER;
    float carry = 0.0f;

    for (int iter = num_iters - 1; iter >= 0; iter--) {
        int base = iter * ELEMS_PER_ITER + lane * 8;

        // Two vectorized loads (8 elements per lane)
        float4 lo = __ldg(reinterpret_cast<const float4*>(row_in + base));
        float4 hi = __ldg(reinterpret_cast<const float4*>(row_in + base + 4));

        // Local suffix sum of 8 elements (right to left)
        float s7 = hi.w;
        float s6 = hi.z + s7;
        float s5 = hi.y + s6;
        float s4 = hi.x + s5;
        float s3 = lo.w + s4;
        float s2 = lo.z + s3;
        float s1 = lo.y + s2;
        float s0 = lo.x + s1;
        // s0 = lane total (sum of all 8 elements)

        // Warp-level suffix scan of lane totals
        float scan_val = s0;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_down_sync(0xffffffff, scan_val, offset);
            if (lane + offset < 32) scan_val += n;
        }

        // Contribution from lanes to the right
        float right_of_lane = scan_val - s0;
        float suffix_carry = right_of_lane + carry;

        s0 += suffix_carry;
        s1 += suffix_carry;
        s2 += suffix_carry;
        s3 += suffix_carry;
        s4 += suffix_carry;
        s5 += suffix_carry;
        s6 += suffix_carry;
        s7 += suffix_carry;

        // Two vectorized stores
        *reinterpret_cast<float4*>(row_out + base) = make_float4(s0, s1, s2, s3);
        *reinterpret_cast<float4*>(row_out + base + 4) = make_float4(s4, s5, s6, s7);

        // Update carry
        float iter_total = __shfl_sync(0xffffffff, scan_val, 0);
        carry += iter_total;
    }

    // Handle remainder if cols not divisible by 256
    int remaining = cols - num_iters * ELEMS_PER_ITER;
    if (remaining > 0) {
        // Fall back to scalar processing for remainder
        int rem_segs = (remaining + 31) / 32;
        for (int seg = rem_segs - 1; seg >= 0; seg--) {
            int idx = num_iters * ELEMS_PER_ITER + seg * 32 + lane;
            float val = (idx < cols) ? row_in[idx] : 0.0f;

            float sv = val;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                float n = __shfl_down_sync(0xffffffff, sv, offset);
                if (lane + offset < 32) sv += n;
            }

            if (idx < cols) row_out[idx] = sv + carry;

            float seg_total = __shfl_sync(0xffffffff, sv, 0);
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
            int nb = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<nb, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        case 1: {
            const int WPB = 8;
            int nb = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<nb, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        case 2: {
            const int WPB = 16;
            int nb = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<nb, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
        default: {
            const int WPB = 8;
            int nb = (rows + WPB - 1) / WPB;
            reverse_cumsum_kernel<WPB><<<nb, WPB * 32, 0, stream>>>(output, input, rows, cols);
            break;
        }
    }
}
