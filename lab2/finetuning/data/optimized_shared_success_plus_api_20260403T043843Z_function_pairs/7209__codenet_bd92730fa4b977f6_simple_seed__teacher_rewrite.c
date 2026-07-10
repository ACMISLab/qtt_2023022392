/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7209
 * Dataset record id: teacher::codenet_bd92730fa4b977f6_simple_seed::skeleton_first_v1
 * sample_id: codenet_bd92730fa4b977f6_simple_seed
 * split: val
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
double path_length_2d(const double *x, const double *y, int n) {
    double sum = 0.0;
    for (int i = 1; i < n; ++i) {
        double dx = x[i] - x[i - 1];
        double dy = y[i] - y[i - 1];
        sum += sqrt(dx * dx + dy * dy);
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double path_length_2d(const double *x, const double *y, int n)
{
    if (n <= 1) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)(n - 1));
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int i = 1;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));

        vfloat64m1_t vx_cur = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vx_prev = __riscv_vle64_v_f64m1(x + i - 1, vl);
        vfloat64m1_t vy_cur = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vy_prev = __riscv_vle64_v_f64m1(y + i - 1, vl);

        vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vx_cur, vx_prev, vl);
        vfloat64m1_t vdy = __riscv_vfsub_vv_f64m1(vy_cur, vy_prev, vl);

        vfloat64m1_t vdx2 = __riscv_vfmul_vv_f64m1(vdx, vdx, vl);
        vfloat64m1_t vdy2 = __riscv_vfmul_vv_f64m1(vdy, vdy, vl);

        vfloat64m1_t vdist2 = __riscv_vfadd_vv_f64m1(vdx2, vdy2, vl);
        vfloat64m1_t vdist = __riscv_vfsqrt_v_f64m1(vdist2, vl);

        vacc = __riscv_vfadd_vv_f64m1(vacc, vdist, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vred);
}
