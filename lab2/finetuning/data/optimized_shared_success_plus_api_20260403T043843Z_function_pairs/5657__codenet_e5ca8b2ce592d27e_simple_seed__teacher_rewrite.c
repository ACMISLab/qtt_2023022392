/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5657
 * Dataset record id: teacher::codenet_e5ca8b2ce592d27e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e5ca8b2ce592d27e_simple_seed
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
double mink(int p, const double *restrict x, const double *restrict y, int n) {
    if (p == 0) {
        double Max = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = x[i] - y[i];
            if (d < 0.0) d = -d;
            Max = (d > Max) ? d : Max;
        }
        return Max;
    }
    return 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double mink(int p, const double *restrict x, const double *restrict y, int n)
{
    if (p != 0) return 0.0;

    if (n <= 0) return 0.0;

    const size_t N = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e64m1(N);
    vfloat64m1_t vmax = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e64m1(N - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vd, vl);
        vmax = __riscv_vfmax_vv_f64m1(vmax, vabs, vl);
        i += vl;
    }

    __riscv_vsetvl_e64m1(1);
    vfloat64m1_t vzero1 = __riscv_vfmv_v_f_f64m1(0.0, 1);

    __riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t red = __riscv_vfredmax_vs_f64m1_f64m1(vmax, vzero1, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(red);
}
