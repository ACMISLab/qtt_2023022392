/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7236
 * Dataset record id: teacher::codenet_090f87275b79eea4_simple_seed::grounded_direct_v1
 * sample_id: codenet_090f87275b79eea4_simple_seed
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
double Chebyshev(const float *restrict x, const float *restrict y, int n) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        double diff = (double)x[i] - (double)y[i];
        diff = diff < 0.0 ? -diff : diff;
        d = diff > d ? diff : d;
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Chebyshev(const float *restrict x, const float *restrict y, int n)
{
    if (n <= 0) return 0.0;

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat64m2_t vmax = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n;) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        const vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        const vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);

        const vfloat64m2_t vdiff = __riscv_vfwsub_vv_f64m2(vx, vy, vl);
        const vfloat64m2_t vabs = __riscv_vfabs_v_f64m2(vdiff, vl);
        vmax = __riscv_vfmax_vv_f64m2(vmax, vabs, vl);

        i += (int)vl;
    }

    const vfloat64m1_t init = __riscv_vfmv_s_f_f64m1(0.0, vlmax);
    const vfloat64m1_t red = __riscv_vfredmax_vs_f64m2_f64m1(vmax, init, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
