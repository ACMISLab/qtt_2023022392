/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6632
 * Dataset record id: teacher::codenet_0a95a449ac38fa69_variant_a::grounded_direct_v1
 * sample_id: codenet_0a95a449ac38fa69_variant_a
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
int count_strict_digit_combinations(int picks, int target_sum) {
    if (picks < 0 || picks > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int dp[11 * 46];
    for (int i = 0; i < 11 * 46; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int used = picks - 1; used >= 0; --used) {
            int *from = dp + used * 46;
            int *to = dp + (used + 1) * 46;
            for (int sum = 0; sum + digit <= target_sum; ++sum) {
                int ways = from[sum];
                if (ways) {
                    to[sum + digit] += ways;
                }
            }
        }
    }

    return dp[picks * 46 + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_combinations(int picks, int target_sum)
{
    if (picks < 0 || picks > 10 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    int dp[11 * 46];
    int idx = 0;
    while (idx < 11 * 46) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(11 * 46 - idx));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + idx), vzero, vl);
        idx += (int)vl;
    }
    dp[0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_sum = target_sum - digit;
        if (max_sum < 0) {
            continue;
        }

        for (int used = picks - 1; used >= 0; --used) {
            int *from = dp + used * 46;
            int *to = dp + (used + 1) * 46;
            int sum = 0;
            int count = max_sum + 1;

            while (sum < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - sum));
                vint32m1_t vfrom = __riscv_vle32_v_i32m1((const int32_t *)(from + sum), vl);
                vint32m1_t vto = __riscv_vle32_v_i32m1((const int32_t *)(to + sum + digit), vl);
                vint32m1_t vnew = __riscv_vadd_vv_i32m1(vto, vfrom, vl);
                __riscv_vse32_v_i32m1((int32_t *)(to + sum + digit), vnew, vl);
                sum += (int)vl;
            }
        }
    }

    return dp[picks * 46 + target_sum];
}
