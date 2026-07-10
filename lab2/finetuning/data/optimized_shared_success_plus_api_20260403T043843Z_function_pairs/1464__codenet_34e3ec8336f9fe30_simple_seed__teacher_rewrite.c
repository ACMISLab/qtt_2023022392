/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1464
 * Dataset record id: teacher::codenet_34e3ec8336f9fe30_simple_seed::grounded_direct_v1
 * sample_id: codenet_34e3ec8336f9fe30_simple_seed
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
double codenet_simple_seed_fp_v1(const double *restrict P, int n, double *restrict dp)
{
    if (!P || !dp || n <= 0) return 0.0;

    const int stride = n + 1;

    dp[0] = 1.0 - P[0];
    dp[1] = P[0];
    if (n >= 2) dp[2] = 0.0;

    for (int i = 1; i < n; ++i) {
        const double pi = P[i];
        const double q = 1.0 - pi;

        double *restrict cur = dp + (long long)i * stride;
        const double *restrict prev = dp + (long long)(i - 1) * stride;

        cur[0] = q * prev[0];

        for (int j = 1; j <= i; ++j) {
            cur[j] = pi * prev[j - 1] + q * prev[j];
        }

        cur[i + 1] = pi * prev[i];
        if (i + 2 <= n) cur[i + 2] = 0.0;
    }

    const double *restrict last = dp + (long long)(n - 1) * stride;
    double ans = 0.0;
    for (int j = n / 2 + 1; j <= n; ++j) ans += last[j];
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double codenet_simple_seed_fp_v1(const double *restrict P, int n, double *restrict dp)
{
    if (!P || !dp || n <= 0) return 0.0;

    const int stride = n + 1;

    dp[0] = 1.0 - P[0];
    dp[1] = P[0];
    if (n >= 2) dp[2] = 0.0;

    for (int i = 1; i < n; ++i) {
        const double pi = P[i];
        const double q = 1.0 - pi;

        double *restrict cur = dp + (long long)i * (long long)stride;
        const double *restrict prev = dp + (long long)(i - 1) * (long long)stride;

        cur[0] = q * prev[0];

        int j = 1;
        while (j <= i) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(i - j + 1));
            vfloat64m1_t vprev_jm1 = __riscv_vle64_v_f64m1(prev + (j - 1), vl);
            vfloat64m1_t vprev_j = __riscv_vle64_v_f64m1(prev + j, vl);
            vfloat64m1_t vmul1 = __riscv_vfmul_vf_f64m1(vprev_jm1, pi, vl);
            vfloat64m1_t vmul2 = __riscv_vfmul_vf_f64m1(vprev_j, q, vl);
            vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vmul1, vmul2, vl);
            __riscv_vse64_v_f64m1(cur + j, vsum, vl);
            j += (int)vl;
        }

        cur[i + 1] = pi * prev[i];
        if (i + 2 <= n) cur[i + 2] = 0.0;
    }

    const double *restrict last = dp + (long long)(n - 1) * (long long)stride;
    int j = n / 2 + 1;
    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - j + 1));
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    while (j <= n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j + 1));
        vfloat64m1_t v = __riscv_vle64_v_f64m1(last + j, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, v, vl);
        j += (int)vl;
    }

    size_t vl = __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
    vfloat64m1_t red = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vl);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
