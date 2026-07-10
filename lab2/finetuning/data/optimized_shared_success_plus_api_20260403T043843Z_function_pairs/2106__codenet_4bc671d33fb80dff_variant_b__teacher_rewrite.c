/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2106
 * Dataset record id: teacher::codenet_4bc671d33fb80dff_variant_b::grounded_direct_v1
 * sample_id: codenet_4bc671d33fb80dff_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
long long count_increasing_sum_patterns(int target, int picks, int max_value, int dp_rows, int dp_cols, long long dp[dp_rows][dp_cols]) {
    if (target < 0 || picks < 0 || max_value <= 0) {
        return 0;
    }
    if (dp_rows < picks + 1 || dp_cols < target + 1) {
        return 0;
    }

    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    const int block = 16;
    for (int value = 1; value <= max_value; ++value) {
        int max_k = value < picks ? value : picks;
        for (int k = max_k; k >= 1; --k) {
            for (int block_hi = target; block_hi >= value; block_hi -= block) {
                int block_lo = block_hi - block + 1;
                if (block_lo < value) {
                    block_lo = value;
                }
                for (int sum = block_hi; sum >= block_lo; --sum) {
                    dp[k][sum] += dp[k - 1][sum - value];
                }
            }
        }
    }

    return dp[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_sum_patterns(int target, int picks, int max_value, int dp_rows,
                                       int dp_cols, long long dp[dp_rows][dp_cols])
{
    if (target < 0 || picks < 0 || max_value <= 0) {
        return 0;
    }
    if (dp_rows < picks + 1 || dp_cols < target + 1) {
        return 0;
    }

    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int value = 1; value <= max_value; ++value) {
        int max_k = (value < picks) ? value : picks;
        for (int k = max_k; k >= 1; --k) {
            long long *dst_row = dp[k];
            long long *src_row = dp[k - 1];
            if (value > target) {
                continue;
            }

            long long *dst = dst_row + value;
            long long *src = src_row;
            size_t remaining = (size_t)(target - value + 1);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e64m1(remaining);
                vint64m1_t vdst =
                    __riscv_vle64_v_i64m1((const int64_t *)dst, vl);
                vint64m1_t vsrc =
                    __riscv_vle64_v_i64m1((const int64_t *)src, vl);
                vdst = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1((int64_t *)dst, vdst, vl);
                dst += vl;
                src += vl;
                remaining -= vl;
            }
        }
    }

    return dp[picks][target];
}
