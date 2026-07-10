/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6843
 * Dataset record id: teacher::codenet_6332d692271e4e0a_variant_b::grounded_direct_v1
 * sample_id: codenet_6332d692271e4e0a_variant_b
 * split: val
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
int count_increasing_digit_combinations(int length, int target_sum, int lower_bound_digit) {
    if (length < 0 || length > 10 || target_sum < 0 || target_sum > 90) return 0;
    if (lower_bound_digit < -1 || lower_bound_digit > 9) return 0;

    int dp[11][91];
    for (int i = 0; i <= 10; ++i) {
        for (int s = 0; s <= 90; ++s) {
            dp[i][s] = 0;
        }
    }

    dp[0][0] = 1;

    for (int d = lower_bound_digit + 1; d <= 9; ++d) {
        for (int len = length; len >= 1; --len) {
            for (int s = target_sum; s >= d; --s) {
                dp[len][s] += dp[len - 1][s - d];
            }
        }
    }

    return dp[length][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_combinations(int length, int target_sum, int lower_bound_digit)
{
    if (length < 0 || length > 10 || target_sum < 0 || target_sum > 90) return 0;
    if (lower_bound_digit < -1 || lower_bound_digit > 9) return 0;

    int dp[11][91];
    for (int i = 0; i <= 10; ++i) {
        int s = 0;
        while (s <= target_sum) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum - s + 1));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dp[i][s], vz, vl);
            s += (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int d = lower_bound_digit + 1; d <= 9; ++d) {
        for (int len = length; len >= 1; --len) {
            int s = d;
            while (s <= target_sum) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target_sum - s + 1));
                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)&dp[len][s], vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&dp[len - 1][s - d], vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1((int32_t *)&dp[len][s], vsum, vl);
                s += (int)vl;
            }
        }
    }

    return dp[length][target_sum];
}
