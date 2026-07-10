/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6590
 * Dataset record id: teacher::codenet_1ab22a8ef16d74d9_variant_b::typed_lane_retry_v1
 * sample_id: codenet_1ab22a8ef16d74d9_variant_b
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
int count_strict_digit_sets(int n, int s, int least_n, int dp[11][91]) {
    if (n < 0 || n > 10 || s < 0 || s > 90) {
        return 0;
    }
    if (least_n < 0) {
        least_n = 0;
    }
    if (least_n > 9) {
        return 0;
    }

    for (int i = 0; i <= 10; ++i) {
        int *row = dp[i];
        for (int j = 0; j <= 90; ++j) {
            row[j] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = least_n; digit < 10; ++digit) {
        for (int pick = n; pick >= 1; --pick) {
            int *cur = dp[pick];
            int *prev = dp[pick - 1];
            for (int sum = s; sum >= digit; --sum) {
                cur[sum] += prev[sum - digit];
            }
        }
    }

    return dp[n][s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_digit_sets(int n, int s, int least_n, int dp[11][91])
{
    if (n < 0 || n > 10 || s < 0 || s > 90) {
        return 0;
    }
    if (least_n < 0) {
        least_n = 0;
    }
    if (least_n > 9) {
        return 0;
    }

    {
        int *p = &dp[0][0];
        size_t total = (size_t)11 * (size_t)91;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(p + idx, vz, vl);
            idx += vl;
        }
    }

    dp[0][0] = 1;

    for (int digit = least_n; digit < 10; ++digit) {
        for (int pick = n; pick >= 1; --pick) {
            int *__restrict cur = dp[pick];
            const int *__restrict prev = dp[pick - 1];
            int sum_hi = s;
            while (sum_hi >= digit) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sum_hi - digit + 1));
                int start = sum_hi - (int)vl + 1;
                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + start, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + (start - digit), vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1(cur + start, vout, vl);
                sum_hi = start - 1;
            }
        }
    }

    return dp[n][s];
}
