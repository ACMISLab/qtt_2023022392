/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6655
 * Dataset record id: teacher::codenet_062a8c718f254c3a_simple_seed::grounded_direct_v1
 * sample_id: codenet_062a8c718f254c3a_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
long long solve_simple_dp(const int *a, int n, long long dp[][21]) {
    for (int j = 0; j <= 20; ++j) {
        dp[1][j] = 0;
    }
    dp[1][a[0]] = 1;
    for (int i = 1; i < n - 1; ++i) {
        for (int j = 0; j <= 20; ++j) {
            long long v = 0;
            if (j - a[i] >= 0) {
                v += dp[i][j - a[i]];
            }
            if (j + a[i] <= 20) {
                v += dp[i][j + a[i]];
            }
            dp[i + 1][j] = v;
        }
    }
    return dp[n - 1][a[n - 1]];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long solve_simple_dp(const int *a, int n, long long dp[][21])
{
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1((int64_t)0, vlmax);

    {
        int64_t *row1 = (int64_t *)dp[1];
        int j = 0;
        while (j < 21) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(21 - j));
            __riscv_vse64_v_i64m1(row1 + j, vzero, vl);
            j += (int)vl;
        }
    }

    dp[1][a[0]] = 1;

    for (int i = 1; i < n - 1; ++i) {
        int ai = a[i];

        if ((unsigned)ai > 20u) {
            for (int j = 0; j <= 20; ++j) {
                long long v = 0;
                if (j - ai >= 0) v += dp[i][j - ai];
                if (j + ai <= 20) v += dp[i][j + ai];
                dp[i + 1][j] = v;
            }
            continue;
        }

        const int64_t *prev = (const int64_t *)dp[i];
        int64_t *next = (int64_t *)dp[i + 1];

        int end_right = (20 - ai < ai - 1) ? (20 - ai) : (ai - 1);
        if (end_right >= 0) {
            int j = 0;
            while (j <= end_right) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(end_right - j + 1));
                vint64m1_t vr = __riscv_vle64_v_i64m1(prev + (j + ai), vl);
                __riscv_vse64_v_i64m1(next + j, vr, vl);
                j += (int)vl;
            }
        }

        if (20 - ai < ai - 1) {
            int start_zero = 20 - ai + 1;
            int end_zero = ai - 1;
            int j = start_zero;
            while (j <= end_zero) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(end_zero - j + 1));
                __riscv_vse64_v_i64m1(next + j, vzero, vl);
                j += (int)vl;
            }
        }

        if (ai <= 10) {
            int start_both = ai;
            int end_both = 20 - ai;
            int j = start_both;
            while (j <= end_both) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(end_both - j + 1));
                vint64m1_t vlv = __riscv_vle64_v_i64m1(prev + (j - ai), vl);
                vint64m1_t vrv = __riscv_vle64_v_i64m1(prev + (j + ai), vl);
                vint64m1_t vs = __riscv_vadd_vv_i64m1(vlv, vrv, vl);
                __riscv_vse64_v_i64m1(next + j, vs, vl);
                j += (int)vl;
            }
        }

        {
            int start_left = (ai > (20 - ai + 1)) ? ai : (20 - ai + 1);
            if (start_left <= 20) {
                int j = start_left;
                while (j <= 20) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(20 - j + 1));
                    vint64m1_t vlv = __riscv_vle64_v_i64m1(prev + (j - ai), vl);
                    __riscv_vse64_v_i64m1(next + j, vlv, vl);
                    j += (int)vl;
                }
            }
        }
    }

    return dp[n - 1][a[n - 1]];
}
