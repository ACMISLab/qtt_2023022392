/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5455
 * Dataset record id: teacher::codenet_d91573446e5cd5c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_d91573446e5cd5c7_simple_seed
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
double Minkp3(int n, const double *restrict x, const double *restrict y) {
    double dist = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        double a = __builtin_fabs(d);
        dist += a * a * a;
    }
    return __builtin_cbrt(dist);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double Minkp3(int n, const double *restrict x, const double *restrict y)
{
    double dist = 0.0;

    if (n > 0) {
        const size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
        const vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
        vfloat64m1_t vacc = vzero;

        const double *xptr = x;
        const double *yptr = y;
        int remaining = n;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(xptr, vl);
            vfloat64m1_t vy = __riscv_vle64_v_f64m1(yptr, vl);

            vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
            vfloat64m1_t va = __riscv_vfabs_v_f64m1(vd, vl);
            vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(va, va, vl);
            vfloat64m1_t v3 = __riscv_vfmul_vv_f64m1(v2, va, vl);
            vacc = __riscv_vfadd_vv_f64m1_tu(vacc, vacc, v3, vl);

            xptr += (ptrdiff_t)vl;
            yptr += (ptrdiff_t)vl;
            remaining -= (int)vl;
        }

        vfloat64m1_t vsum =
            __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
        __riscv_vse64_v_f64m1(&dist, vsum, 1);
    }

    return __builtin_cbrt(dist);
}
