/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2567
 * Dataset record id: teacher::codenet_5c9809c21f00bbcf_simple_seed::grounded_direct_v1
 * sample_id: codenet_5c9809c21f00bbcf_simple_seed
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
double distance2(int n, const double *restrict x, const double *restrict y) {
    extern double sqrt(double);

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        sum += d * d;
    }
    return sqrt(sum);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double distance2(int n, const double *restrict x, const double *restrict y)
{
    double sqrt(double);

    double sum = 0.0;
    if (n <= 0) {
        return sqrt(sum);
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vsum = __riscv_vfmacc_vv_f64m1(vsum, vd, vd, vl);
        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    sum = __riscv_vfmv_f_s_f64m1_f64(vred);
    return sqrt(sum);
}
