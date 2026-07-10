/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1940
 * Dataset record id: teacher::codenet_4593121f7e1b88cb_simple_seed::grounded_direct_v1
 * sample_id: codenet_4593121f7e1b88cb_simple_seed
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
double dist(int x, int y, const double *restrict a, int m) {
    double z = 0.0;
    const double *restrict ax = a + (long long)x * m;
    const double *restrict ay = a + (long long)y * m;
    for (int i = 0; i < m; ++i) {
        double d = ax[i] - ay[i];
        double ad = (d < 0.0) ? -d : d;
        z += ad * ad;
    }
    return z;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double dist(int x, int y, const double *restrict a, int m)
{
    if (m <= 0) {
        return 0.0;
    }

    const double *restrict ax = a + (long long)x * m;
    const double *restrict ay = a + (long long)y * m;

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)m);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < m;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(m - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(ax + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(ay + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vsq = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vsq, vl);
        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1((size_t)m);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum = __riscv_vfredusum_vs_f64m1_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vsum);
}
