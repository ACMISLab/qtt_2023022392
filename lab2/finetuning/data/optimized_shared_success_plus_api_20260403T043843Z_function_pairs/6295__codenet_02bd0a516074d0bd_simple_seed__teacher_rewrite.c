/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6295
 * Dataset record id: teacher::codenet_02bd0a516074d0bd_simple_seed::skeleton_first_v1
 * sample_id: codenet_02bd0a516074d0bd_simple_seed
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
double sup(double *a, int n, double t, double m) {
    double rv = m;
    int limit = n + 2;
    if (!a || limit <= 0) return rv;
    for (int i = 0; i < limit; ++i) {
        double s = a[i] + t;
        rv = (s < rv) ? s : rv;
        a[i] = s;
    }
    return rv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double sup(double *a, int n, double t, double m)
{
    double rv = m;
    int limit = n + 2;
    if (!a || limit <= 0) return rv;

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
    vfloat64m1_t vmin = __riscv_vfmv_v_f_f64m1(rv, vlmax);

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vs = __riscv_vfadd_vf_f64m1(va, t, vl);
        __riscv_vse64_v_f64m1(a + i, vs, vl);
        vmin = __riscv_vfmin_vv_f64m1(vmin, vs, vl);
        i += (int)vl;
    }

    vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(rv, vlmax);
    vfloat64m1_t vred = __riscv_vfredmin_vs_f64m1_f64m1(vmin, vinit, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
