/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3468
 * Dataset record id: teacher::codenet_83a4ca736ea27f28_simple_seed::grounded_direct_v1
 * sample_id: codenet_83a4ca736ea27f28_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double rvv_simple_seed_fp_v1(const double *restrict heads, int N, double *restrict dp) {
    const int stride = N + 1;

    dp[0 * stride + 0] = 1.0;

    for (int i = 1; i <= N; ++i) {
        const double p = heads[i - 1];
        const double q = 1.0 - p;

        const double *restrict prev = dp + (i - 1) * stride;
        double *restrict cur = dp + i * stride;

        cur[0] = q * prev[0];

        for (int j = 1; j < i; ++j) {
            cur[j] = (q * prev[j]) + (p * prev[j - 1]);
        }

        cur[i] = p * prev[i - 1];
    }

    return dp[N * stride + N];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_simple_seed_fp_v1(const double *restrict heads, int N, double *restrict dp)
{
    const int stride = N + 1;

    dp[0 * stride + 0] = 1.0;

    for (int i = 1; i <= N; ++i) {
        const double p = heads[i - 1];
        const double q = 1.0 - p;

        const double *restrict prev = dp + (i - 1) * stride;
        double *restrict cur = dp + i * stride;

        cur[0] = q * prev[0];

        int j = 1;
        const double *prev_j = prev + 1;
        const double *prev_jm1 = prev;
        double *cur_j = cur + 1;
        while (j < i) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(i - j));
            vfloat64m2_t v_prev_j = __riscv_vle64_v_f64m2(prev_j, vl);
            vfloat64m2_t v_prev_jm1 = __riscv_vle64_v_f64m2(prev_jm1, vl);

            vfloat64m2_t v_q_prev = __riscv_vfmul_vf_f64m2(v_prev_j, q, vl);
            vfloat64m2_t v_p_prev = __riscv_vfmul_vf_f64m2(v_prev_jm1, p, vl);
            vfloat64m2_t v_cur = __riscv_vfadd_vv_f64m2(v_q_prev, v_p_prev, vl);

            __riscv_vse64_v_f64m2(cur_j, v_cur, vl);
            prev_j += (ptrdiff_t)vl;
            prev_jm1 += (ptrdiff_t)vl;
            cur_j += (ptrdiff_t)vl;
            j += (int)vl;
        }

        cur[i] = p * prev[i - 1];
    }

    return dp[N * stride + N];
}
