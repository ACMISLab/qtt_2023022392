/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1554
 * Dataset record id: teacher::codenet_37810f06ca2d1cc1_variant_b::grounded_direct_v1
 * sample_id: codenet_37810f06ca2d1cc1_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int count_distinct_digit_combinations(int pick_count, int target_sum) {
    if (pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    int dp[11][91];
    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 90; ++c) {
            dp[r][c] = 0;
        }
    }
    dp[0][0] = 1;

    for (int digit = 0; digit < 10; ++digit) {
        for (int used = pick_count - 1; used >= 0; --used) {
            for (int sum = 0; sum + digit <= target_sum; ++sum) {
                int ways = dp[used][sum];
                if (ways != 0) {
                    dp[used + 1][sum + digit] += ways;
                }
            }
        }
    }

    return dp[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_distinct_digit_combinations(int pick_count, int target_sum)
{
    if (pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    int32_t dp[11][91];
    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 90; ++c) {
            dp[r][c] = 0;
        }
    }
    dp[0][0] = 1;

    for (int digit = 0; digit < 10; ++digit) {
        if (digit > target_sum) {
            continue;
        }
        int limit = target_sum - digit;

        for (int used = pick_count - 1; used >= 0; --used) {
            int32_t *src = dp[used];
            int32_t *dst = dp[used + 1];

            for (int sum = 0; sum <= limit; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(limit - sum + 1));
                vint32m4_t vways = __riscv_vle32_v_i32m4(src + sum, vl);
                vint32m4_t vdst = __riscv_vle32_v_i32m4(dst + sum + digit, vl);
                vdst = __riscv_vadd_vv_i32m4(vdst, vways, vl);
                __riscv_vse32_v_i32m4(dst + sum + digit, vdst, vl);
                sum += (int)vl;
            }
        }
    }

    return (int)dp[pick_count][target_sum];
}
