/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3507
 * Dataset record id: teacher::codenet_86051deea4b3086e_simple_seed::grounded_direct_v1
 * sample_id: codenet_86051deea4b3086e_simple_seed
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
double distance1(const double *restrict x, const double *restrict y, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        sum += (d < 0.0) ? -d : d;
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double distance1(const double *restrict x, const double *restrict y, int n)
{
    const size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 0;
    while (i + (int)vlmax <= n) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
        vfloat64m1_t va = __riscv_vfabs_v_f64m1(vd, vlmax);
        vsum = __riscv_vfadd_vv_f64m1(vsum, va, vlmax);
        i += (int)vlmax;
    }

    double tail_sum = 0.0;
    for (; i < n; ++i) {
        double d = x[i] - y[i];
        tail_sum += (d < 0.0) ? -d : d;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred) + tail_sum;
}
