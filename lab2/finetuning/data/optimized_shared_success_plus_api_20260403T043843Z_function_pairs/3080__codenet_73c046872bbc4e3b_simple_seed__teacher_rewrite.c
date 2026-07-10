/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3080
 * Dataset record id: teacher::codenet_73c046872bbc4e3b_simple_seed::grounded_direct_v1
 * sample_id: codenet_73c046872bbc4e3b_simple_seed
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
double codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict head, const double *restrict tail, int n)
{
    if (n < 0) return 0.0;

    long long stride = (long long)n + 1;
    dp[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        long long prev = (long long)(i - 1) * stride;
        long long cur = (long long)i * stride;

        dp[prev + i] = 0.0;
        dp[cur + 0] = tail[i] * dp[prev + 0];

        for (int j = 1; j <= i; ++j) {
            dp[cur + j] = head[i] * dp[prev + (j - 1)] + tail[i] * dp[prev + j];
        }
    }

    double ans = 0.0;
    long long base = (long long)n * stride;
    for (int j = 0; j <= n; ++j) {
        ans += dp[base + j];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(double *restrict dp, const double *restrict head, const double *restrict tail, int n)
{
    if (n < 0) return 0.0;

    long long stride = (long long)n + 1;
    dp[0] = 1.0;

    for (int i = 1; i <= n; ++i) {
        long long prev = (long long)(i - 1) * stride;
        long long cur = (long long)i * stride;

        dp[prev + i] = 0.0;
        double tail_i = tail[i];
        double head_i = head[i];
        dp[cur + 0] = tail_i * dp[prev + 0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));
            const double *p_prev_jm1 = dp + (prev + (long long)(j - 1));
            const double *p_prev_j = dp + (prev + (long long)j);
            double *p_cur_j = dp + (cur + (long long)j);

            vfloat64m1_t v_prev_jm1 = __riscv_vle64_v_f64m1(p_prev_jm1, vl);
            vfloat64m1_t v_prev_j = __riscv_vle64_v_f64m1(p_prev_j, vl);

            vfloat64m1_t v_a = __riscv_vfmul_vf_f64m1(v_prev_jm1, head_i, vl);
            vfloat64m1_t v_b = __riscv_vfmul_vf_f64m1(v_prev_j, tail_i, vl);
            vfloat64m1_t v_out = __riscv_vfadd_vv_f64m1(v_a, v_b, vl);

            __riscv_vse64_v_f64m1(p_cur_j, v_out, vl);
            j += (int)vl;
        }
    }

    const long long base = (long long)n * stride;
    const double *row = dp + base;
    const int len = n + 1;

    const int vlmax_i = (int)__riscv_vsetvl_e64m1((size_t)len);
    const size_t vlmax = (size_t)vlmax_i;

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    int j = 0;
    for (; j + vlmax_i <= len; j += vlmax_i) {
        const size_t vl = vlmax;
        const vfloat64m1_t v = __riscv_vle64_v_f64m1(row + j, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
    }

    double tail_sum = 0.0;
    for (; j < len; ++j) {
        tail_sum += row[j];
    }

    const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const vfloat64m1_t vres = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    const double ans = __riscv_vfmv_f_s_f64m1_f64(vres);
    return ans + tail_sum;
}
