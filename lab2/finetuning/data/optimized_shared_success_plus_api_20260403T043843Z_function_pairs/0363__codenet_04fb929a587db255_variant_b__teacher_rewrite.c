/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0363
 * Dataset record id: teacher::codenet_04fb929a587db255_variant_b::grounded_direct_v1
 * sample_id: codenet_04fb929a587db255_variant_b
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
long long count_unique_digit_sums(int picks, int target_sum, long long dp[10][37]) {
    int r, c, digit, used, sum;

    if (picks < 0 || picks > 9 || target_sum < 0 || target_sum > 36) {
        return 0;
    }

    for (r = 0; r <= 9; ++r) {
        for (c = 0; c <= 36; ++c) {
            dp[r][c] = 0;
        }
    }

    dp[0][0] = 1;

    for (digit = 0; digit <= 8; ++digit) {
        for (used = picks - 1; used >= 0; --used) {
            for (sum = 0; sum + digit <= 36; ++sum) {
                long long ways = dp[used][sum];
                if (ways != 0) {
                    dp[used + 1][sum + digit] += ways;
                }
            }
        }
    }

    return dp[picks][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_unique_digit_sums(int picks, int target_sum, long long dp[10][37])
{
    int r, used, digit;

    if (picks < 0 || picks > 9 || target_sum < 0 || target_sum > 36) {
        return 0;
    }

    for (r = 0; r <= 9; ++r) {
        size_t remaining = 37;
        int64_t *row_ptr = (int64_t *)&dp[r][0];
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1(remaining);
            vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1(row_ptr, zeros, vl);
            row_ptr += vl;
            remaining -= vl;
        }
    }

    dp[0][0] = 1;

    for (digit = 0; digit <= 8; ++digit) {
        int len = 37 - digit;
        int used_max = picks - 1;
        if (used_max > digit) {
            used_max = digit;
        }
        for (used = used_max; used >= 0; --used) {
            const int64_t *src_ptr = (const int64_t *)&dp[used][0];
            int64_t *dst_ptr = (int64_t *)&dp[used + 1][digit];
            size_t remaining = (size_t)len;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e64m1(remaining);
                vint64m1_t src_v = __riscv_vle64_v_i64m1(src_ptr, vl);
                vint64m1_t dst_v = __riscv_vle64_v_i64m1(dst_ptr, vl);
                vint64m1_t sum_v = __riscv_vadd_vv_i64m1(dst_v, src_v, vl);
                __riscv_vse64_v_i64m1(dst_ptr, sum_v, vl);
                src_ptr += vl;
                dst_ptr += vl;
                remaining -= vl;
            }
        }
    }

    return dp[picks][target_sum];
}
