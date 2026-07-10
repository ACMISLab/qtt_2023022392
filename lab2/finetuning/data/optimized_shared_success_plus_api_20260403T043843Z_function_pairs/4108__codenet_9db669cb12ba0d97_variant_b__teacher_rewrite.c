/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4108
 * Dataset record id: teacher::codenet_9db669cb12ba0d97_variant_b::grounded_direct_v1
 * sample_id: codenet_9db669cb12ba0d97_variant_b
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
int count_strict_digit_sums(int picks, int target_sum, int start_digit) {
    if (picks == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (picks < 0 || target_sum < 0) {
        return 0;
    }
    if (start_digit < -1 || start_digit >= 9) {
        return 0;
    }
    if (picks > 9 - start_digit || target_sum > 45) {
        return 0;
    }

    int dp[10][46];
    for (int i = 0; i < 10; ++i) {
        for (int s = 0; s < 46; ++s) {
            dp[i][s] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = start_digit + 1; digit < 10; ++digit) {
        for (int used = picks; used >= 1; --used) {
            for (int sum = target_sum; sum >= digit; --sum) {
                dp[used][sum] += dp[used - 1][sum - digit];
            }
        }
    }

    return dp[picks][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_sums(int picks, int target_sum, int start_digit)
{
    if (picks == 0) {
        return target_sum == 0 ? 1 : 0;
    }
    if (picks < 0 || target_sum < 0) {
        return 0;
    }
    if (start_digit < -1 || start_digit >= 9) {
        return 0;
    }
    if (picks > 9 - start_digit || target_sum > 45) {
        return 0;
    }

    int dp[10][46];

    {
        int32_t *p = (int32_t *)&dp[0][0];
        int remaining = 10 * 46;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p, vz, vl);
            p += (int)vl;
            remaining -= (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int digit = start_digit + 1; digit < 10; ++digit) {
        for (int used = picks; used >= 1; --used) {
            int sum = target_sum;
            while (sum >= digit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sum - digit + 1));
                int base = sum - (int)vl + 1;

                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)&dp[used][base], vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&dp[used - 1][base - digit], vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1((int32_t *)&dp[used][base], vout, vl);

                sum -= (int)vl;
            }
        }
    }

    return dp[picks][target_sum];
}
