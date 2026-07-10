/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4832
 * Dataset record id: teacher::codenet_bcb19340cb6a0023_simple_seed::grounded_direct_v1
 * sample_id: codenet_bcb19340cb6a0023_simple_seed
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
double distance3(int n, const double *restrict x, const double *restrict y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = x[i] - y[i];
        double ad = (d < 0.0) ? -d : d;
        sum += d * d * ad;
    }
    if (sum <= 0.0) return 0.0;

    double r = (sum > 1.0) ? sum : 1.0;
    for (int it = 0; it < 8; ++it) {
        double r2 = r * r;
        r = (2.0 * r + sum / r2) * (1.0 / 3.0);
    }
    return r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double distance3(int n, const double *restrict x, const double *restrict y)
{
    if (n <= 0) return 0.0;

    const size_t n_u = (size_t)n;
    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);

    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    size_t i = 0;
    for (; i + vlmax <= n_u; i += vlmax) {
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vlmax);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vlmax);

        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vlmax);
        vfloat64m1_t vdd = __riscv_vfmul_vv_f64m1(vd, vd, vlmax);
        vfloat64m1_t vad = __riscv_vfabs_v_f64m1(vd, vlmax);
        vfloat64m1_t vterm = __riscv_vfmul_vv_f64m1(vdd, vad, vlmax);

        vsum = __riscv_vfadd_vv_f64m1(vsum, vterm, vlmax);
    }
    while (i < n_u) {
        size_t vl = __riscv_vsetvl_e64m1(n_u - i);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);

        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vdd = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vfloat64m1_t vad = __riscv_vfabs_v_f64m1(vd, vl);
        vfloat64m1_t vterm = __riscv_vfmul_vv_f64m1(vdd, vad, vl);

        vsum = __riscv_vfadd_vv_f64m1(vsum, vterm, vl);
        i += vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double sum = __riscv_vfmv_f_s_f64m1_f64(vred);

    if (sum <= 0.0) return 0.0;

    double r = (sum > 1.0) ? sum : 1.0;
    for (int it = 0; it < 8; ++it) {
        double r2 = r * r;
        r = (2.0 * r + sum / r2) * (1.0 / 3.0);
    }
    return r;
}
