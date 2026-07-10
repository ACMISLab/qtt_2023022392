/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6379
 * Dataset record id: teacher::codenet_984553c76471b050_simple_seed::skeleton_first_v1
 * sample_id: codenet_984553c76471b050_simple_seed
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
double minkowsky3(int n, const double *restrict x, const double *restrict y) {
    double ret = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = fabs(x[i] - y[i]);
        ret += d * d * d;
    }
    return cbrt(ret);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double minkowsky3(int n, const double *restrict x, const double *restrict y)
{
double cbrt(double);

    size_t nsz = (size_t)n;
    size_t vlmax = __riscv_vsetvl_e64m1(nsz);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (size_t i = 0; i < nsz; ) {
        size_t vl = __riscv_vsetvl_e64m1(nsz - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);

        vfloat64m1_t vdiff = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(vdiff, vl);

        vfloat64m1_t v2 = __riscv_vfmul_vv_f64m1(vabs, vabs, vl);
        vfloat64m1_t v3 = __riscv_vfmul_vv_f64m1(v2, vabs, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, v3, vl);
        i += vl;
    }

    vfloat64m1_t vsum0 = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vsum0, vlmax);
    double ret = 0.0;
    __riscv_vse64_v_f64m1(&ret, vsum, 1);
    return cbrt(ret);
}
