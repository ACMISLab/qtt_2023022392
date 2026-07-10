/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5754
 * Dataset record id: teacher::codenet_ecfd67145d2f093f_simple_seed::grounded_direct_v1
 * sample_id: codenet_ecfd67145d2f093f_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
double rvv_seed_fp_simple(int n, const double *head, const double *tail, double *dp) {
    if (n <= 0 || !head || !tail || !dp) return 0.0;
    for (int j = 0; j <= n; ++j) dp[j] = 0.0;
    dp[0] = 1.0;
    double ans = 0.0;
    int threshold = n / 2 + 1;
    for (int i = 1; i <= n; ++i) {
        double hi = head[i];
        double ti = tail[i];
        for (int j = i; j >= 1; --j) {
            dp[j] = hi * dp[j - 1] + ti * dp[j];
            if (i == n && j >= threshold) ans += dp[j];
        }
        dp[0] = ti * dp[0];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_fp_simple(int n, const double *head, const double *tail, double *dp)
{
    if (n <= 0 || !head || !tail || !dp) return 0.0;

    int m = n + 1;
    size_t vl0 = __riscv_vsetvl_e64m1((size_t)m);
    vfloat64m1_t vzero0 = __riscv_vfmv_v_f_f64m1(0.0, vl0);
    for (int j = 0; j < m;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - j));
        __riscv_vse64_v_f64m1(dp + j, vzero0, vl);
        j += (int)vl;
    }
    dp[0] = 1.0;

    int threshold = n / 2 + 1;

    for (int i = 1; i <= n; ++i) {
        double hi = head[i];
        double ti = tail[i];

        int j = i;
        while (j >= 1) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)j);
            int base = j - (int)vl + 1;

            vfloat64m1_t vcur = __riscv_vle64_v_f64m1((const double *)(dp + base), vl);
            vfloat64m1_t vprev = __riscv_vle64_v_f64m1((const double *)(dp + base - 1), vl);

            vfloat64m1_t v1 = __riscv_vfmul_vf_f64m1(vprev, hi, vl);
            vfloat64m1_t v2 = __riscv_vfmul_vf_f64m1(vcur, ti, vl);
            vfloat64m1_t vout = __riscv_vfadd_vv_f64m1(v1, v2, vl);

            __riscv_vse64_v_f64m1((double *)(dp + base), vout, vl);

            j = base - 1;
        }

        dp[0] = ti * dp[0];
    }

    double ans = 0.0;
    if (threshold <= n) {
        int cnt = n - threshold + 1;
        size_t vlmax = __riscv_vsetvl_e64m1((size_t)cnt);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

        for (int off = 0; off < cnt;) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cnt - off));
            vfloat64m1_t v = __riscv_vle64_v_f64m1(dp + threshold + off, vl);
            vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, v, vl);
            off += (int)vl;
        }

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
        vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        ans = __riscv_vfmv_f_s_f64m1_f64(vred);
    }

    return ans;
}
