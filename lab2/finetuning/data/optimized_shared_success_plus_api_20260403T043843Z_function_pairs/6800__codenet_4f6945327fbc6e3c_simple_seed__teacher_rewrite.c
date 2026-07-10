/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6800
 * Dataset record id: teacher::codenet_4f6945327fbc6e3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f6945327fbc6e3c_simple_seed
 * split: val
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
double max_abs_diff_f64(const double *restrict x, const double *restrict y, int n)
{
    extern double fabs(double);

    double maxv = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(x[i] - y[i]);
        maxv = (d > maxv) ? d : maxv;
    }
    return maxv;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_abs_diff_f64(const double *restrict x, const double *restrict y, int n)
{
    if (n <= 0) return 0.0;

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e64m1(n_u);

    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i < n_u) {
        const size_t vl = __riscv_vsetvl_e64m1(n_u - i);

        const vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        const vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        const vfloat64m1_t vabsd =
            __riscv_vfabs_v_f64m1(__riscv_vfsub_vv_f64m1(vx, vy, vl), vl);

        vmax = __riscv_vfmax_vv_f64m1(vmax, vabsd, vl);
        i += vl;
    }

    const vfloat64m1_t vinit = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    const vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vinit, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
