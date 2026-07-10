/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5214
 * Dataset record id: teacher::codenet_ce62fa89e653e9e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_ce62fa89e653e9e0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void simple_seed(int M, int N, int *restrict dp, int *restrict dp1, int *restrict dp2) {
    if (M > 0) dp[0] = 0;
    if (N > 0) {
        dp1[0] = 0;
        dp2[0] = 0;
    }

    for (int i = 1; i < M; ++i) {
        dp[i] = i * (i + 1) * (i + 2) / 6;
    }

    for (int i = 1; i < N; ++i) {
        int best1 = N;
        int best2 = N;

        for (int j = 1; j < N && dp[j] <= i; ++j) {
            int idx = i - dp[j];
            int c1 = dp1[idx] + 1;
            best1 = (c1 < best1) ? c1 : best1;

            int c2 = dp2[idx] + 1;
            best2 = ((dp[j] & 1) && (c2 < best2)) ? c2 : best2;
        }

        dp1[i] = best1;
        dp2[i] = best2;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int M, int N, int *restrict dp, int *restrict dp1, int *restrict dp2)
{
    if (M > 0) dp[0] = 0;
    if (N > 0) {
        dp1[0] = 0;
        dp2[0] = 0;
    }

    {
        enum { MAX_COEFF = 256 };
        static int init = 0;
        static int32_t c1[MAX_COEFF];
        static int32_t c2[MAX_COEFF];
        static int32_t c3[MAX_COEFF];
        if (!init) {
            for (int t = 0; t < MAX_COEFF; ++t) {
                c1[t] = (int32_t)t;
                c2[t] = (int32_t)(((int64_t)t * (int64_t)(t - 1)) / 2);
                c3[t] = (int32_t)(((int64_t)t * (int64_t)(t - 1) * (int64_t)(t - 2)) / 6);
            }
            init = 1;
        }

        for (int i = 1; i < M; ) {
            size_t remaining = (size_t)(M - i);
            size_t avl = remaining < (size_t)MAX_COEFF ? remaining : (size_t)MAX_COEFF;
            size_t vl = __riscv_vsetvl_e32m1(avl);

            int32_t n = (int32_t)i;
            int32_t T0 = (int32_t)(((int64_t)n * (int64_t)(n + 1) * (int64_t)(n + 2)) / 6);
            int32_t d1 = (int32_t)(((int64_t)(n + 1) * (int64_t)(n + 2)) / 2);
            int32_t d2 = (int32_t)(n + 2);

            vint32m1_t vC1 = __riscv_vle32_v_i32m1(c1, vl);
            vint32m1_t vC2 = __riscv_vle32_v_i32m1(c2, vl);
            vint32m1_t vC3 = __riscv_vle32_v_i32m1(c3, vl);

            vint32m1_t vT = __riscv_vmv_v_x_i32m1(T0, vl);
            vint32m1_t vT1 = __riscv_vmul_vx_i32m1(vC1, d1, vl);
            vint32m1_t vT2 = __riscv_vmul_vx_i32m1(vC2, d2, vl);

            vT = __riscv_vadd_vv_i32m1(vT, vT1, vl);
            vT = __riscv_vadd_vv_i32m1(vT, vT2, vl);
            vT = __riscv_vadd_vv_i32m1(vT, vC3, vl);

            __riscv_vse32_v_i32m1((int32_t *)(dp + i), vT, vl);
            i += (int)vl;
        }
    }

    for (int i = 1; i < N; ++i) {
        int best1 = N;
        int best2 = N;

        for (int j = 1; j < N && dp[j] <= i; ++j) {
            int idx = i - dp[j];
            int c1v = dp1[idx] + 1;
            best1 = (c1v < best1) ? c1v : best1;

            int c2v = dp2[idx] + 1;
            best2 = ((dp[j] & 1) && (c2v < best2)) ? c2v : best2;
        }

        dp1[i] = best1;
        dp2[i] = best2;
    }
}
