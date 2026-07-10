/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4117
 * Dataset record id: teacher::codenet_9e21add1ddf21533_variant_b::grounded_direct_v1
 * sample_id: codenet_9e21add1ddf21533_variant_b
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
int count_strict_digit_combinations(int n, int s, int begin) {
    if (n <= 0 || n > 10 || begin < 0 || begin > 9 || s < 0 || s > 90) {
        return 0;
    }

    int min_possible = 0;
    int max_possible = 0;
    for (int i = 0; i < n; ++i) {
        int d = begin + i;
        if (d > 9) {
            return 0;
        }
        min_possible += d;
        max_possible += 9 - i;
    }
    if (s < min_possible || s > max_possible) {
        return 0;
    }

    int dp[11][91];
    for (int len = 0; len <= n; ++len) {
        for (int sum = 0; sum <= s; ++sum) {
            dp[len][sum] = 0;
        }
    }
    dp[0][0] = 1;

    for (int digit = begin; digit <= 9; ++digit) {
        for (int len = n; len >= 1; --len) {
            for (int sum = s; sum >= digit; --sum) {
                dp[len][sum] += dp[len - 1][sum - digit];
            }
        }
    }

    return dp[n][s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_combinations(int n, int s, int begin)
{
    if (n <= 0 || n > 10 || begin < 0 || begin > 9 || s < 0 || s > 90) {
        return 0;
    }

    int min_possible = 0;
    int max_possible = 0;
    for (int i = 0; i < n; ++i) {
        int d = begin + i;
        if (d > 9) {
            return 0;
        }
        min_possible += d;
        max_possible += 9 - i;
    }
    if (s < min_possible || s > max_possible) {
        return 0;
    }

    int dp[11][91];

    for (int len = 0; len <= n; ++len) {
        int sum = 0;
        int32_t *row = (int32_t *)&dp[len][0];
        while (sum <= s) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(s - sum + 1));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(row + sum, vz, vl);
            sum += (int)vl;
        }
    }
    dp[0][0] = 1;

    for (int digit = begin; digit <= 9; ++digit) {
        for (int len = n; len >= 1; --len) {
            int max_k = s - digit;
            if (max_k < 0) {
                continue;
            }

            int k = 0;
            int32_t *dst = (int32_t *)&dp[len][digit];
            const int32_t *src = (const int32_t *)&dp[len - 1][0];

            while (k <= max_k) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(max_k - k + 1));
                vint32m8_t vdst = __riscv_vle32_v_i32m8(dst + k, vl);
                vint32m8_t vsrc = __riscv_vle32_v_i32m8(src + k, vl);
                vint32m8_t vout = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                __riscv_vse32_v_i32m8(dst + k, vout, vl);
                k += (int)vl;
            }
        }
    }

    return dp[n][s];
}
