/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7035
 * Dataset record id: teacher::codenet_b3b3a1ed23288101_simple_seed::grounded_direct_v1
 * sample_id: codenet_b3b3a1ed23288101_simple_seed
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
double max_abs_diff_f64(const double *restrict X, const double *restrict Y, int n) {
    double max = 0.0;
    for (int i = 0; i < n; i++) {
        double d = X[i] - Y[i];
        d = (d < 0.0) ? -d : d;
        max = (d > max) ? d : max;
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double max_abs_diff_f64(const double *restrict X, const double *restrict Y, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(X + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(Y + i, vl);
        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
        i += (int)vl;
    }

    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vacc, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
