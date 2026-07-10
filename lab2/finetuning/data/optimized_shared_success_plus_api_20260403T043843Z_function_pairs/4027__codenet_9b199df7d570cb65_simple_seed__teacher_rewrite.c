/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4027
 * Dataset record id: teacher::codenet_9b199df7d570cb65_simple_seed::grounded_direct_v1
 * sample_id: codenet_9b199df7d570cb65_simple_seed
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
double Manhattan_f32(const float *restrict x, const float *restrict y, int n) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) {
        float diff = x[i] - y[i];
        d += (diff < 0.0f) ? -(double)diff : (double)diff;
    }
    return d;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Manhattan_f32(const float *restrict x, const float *restrict y, int n)
{
    if (n <= 0) return 0.0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(vx, vy, vl);
        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vdiff, vl);
        vfloat64m2_t vabs64 = __riscv_vfwcvt_f_f_v_f64m2(vabs, vl);

        vacc = __riscv_vfadd_vv_f64m2(vacc, vabs64, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredusum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}
