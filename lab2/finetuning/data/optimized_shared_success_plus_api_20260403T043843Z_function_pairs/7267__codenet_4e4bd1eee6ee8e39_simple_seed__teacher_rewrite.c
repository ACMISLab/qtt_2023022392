/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7267
 * Dataset record id: teacher::codenet_4e4bd1eee6ee8e39_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e4bd1eee6ee8e39_simple_seed
 * split: test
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
double simple_mean_f64(const double *restrict S, int n) {
    if (n <= 0) return 0.0;
    double Sum = 0.0;
    for (int i = 0; i < n; ++i) {
        Sum += S[i];
    }
    return Sum / (double)n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_mean_f64(const double *restrict S, int n)
{
    if (n <= 0) return 0.0;

    size_t len = (size_t)n;
    size_t i = 0;

    size_t vlmax = __riscv_vsetvl_e64m1(len);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (; i + vlmax <= len; i += vlmax) {
        vfloat64m1_t v = __riscv_vle64_v_f64m1(S + i, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vlmax);
    }

    if (i < len) {
        size_t vl = __riscv_vsetvl_e64m1(len - i);
        vfloat64m1_t v = __riscv_vle64_v_f64m1(S + i, vl);
        vsum = __riscv_vfadd_vv_f64m1(vsum, v, vl);
        i += vl;
    }

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vacc, vlmax);

    double tmp[1];
    __riscv_vse64_v_f64m1(tmp, vred, 1);
    double Sum = tmp[0];

    return Sum / (double)n;
}
