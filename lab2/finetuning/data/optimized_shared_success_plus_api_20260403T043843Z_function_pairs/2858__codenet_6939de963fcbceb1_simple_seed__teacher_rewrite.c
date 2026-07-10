/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2858
 * Dataset record id: teacher::codenet_6939de963fcbceb1_simple_seed::grounded_direct_v1
 * sample_id: codenet_6939de963fcbceb1_simple_seed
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
double simple_seed_fp(double *dst, const double *src, int n, const double *curr) {
    if (n <= 0) return 0.0;
    double nn = (double)n;
    double c0 = curr[0];
    double c1 = curr[1];
    double c2 = curr[2];
    double denom = nn - c0;
    double inv = (denom != 0.0) ? (nn / denom) : 0.0;
    double w1 = (c1 > 0.0) ? (c1 / nn) : 0.0;
    double w2 = (c2 > 0.0) ? (c2 / nn) : 0.0;
    double remain = nn - (c0 + c1 + c2);
    double w0 = (remain > 0.0) ? (remain / nn) : 0.0;
    double ans = inv + inv * (w1 * (c0 + 1.0) + w2 * (c1 + 1.0) + w0);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = src[i] * inv + ans;
        dst[i] = r;
        acc += r;
    }
    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed_fp(double *dst, const double *src, int n, const double *curr)
{
    if (n <= 0) return 0.0;

    double nn = (double)n;
    double c0 = curr[0];
    double c1 = curr[1];
    double c2 = curr[2];

    double denom = nn - c0;
    double inv = (denom != 0.0) ? (nn / denom) : 0.0;

    double w1 = (c1 > 0.0) ? (c1 / nn) : 0.0;
    double w2 = (c2 > 0.0) ? (c2 / nn) : 0.0;

    double remain = nn - (c0 + c1 + c2);
    double w0 = (remain > 0.0) ? (remain / nn) : 0.0;

    double ans = inv + inv * (w1 * (c0 + 1.0) + w2 * (c1 + 1.0) + w0);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vsrc = __riscv_vle64_v_f64m1(src + i, vl);
        vfloat64m1_t vout = __riscv_vfadd_vf_f64m1(__riscv_vfmul_vf_f64m1(vsrc, inv, vl), ans, vl);
        __riscv_vse64_v_f64m1(dst + i, vout, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vout, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
