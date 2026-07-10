/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2681
 * Dataset record id: teacher::codenet_6293dc69beaef81e_simple_seed::grounded_direct_v1
 * sample_id: codenet_6293dc69beaef81e_simple_seed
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
void rvv_seed_l123_linf_diff_f64(const double *restrict x, const double *restrict y, int n, double *restrict out4)
{
    double fabs(double);
    double sqrt(double);
    double pow(double, double);

    double m1 = 0.0, m2 = 0.0, m3 = 0.0, minf = 0.0;

    for (int i = 0; i < n; i++) {
        double d = x[i] - y[i];
        double ad = fabs(d);
        m1 += ad;
        m2 += d * d;
        m3 += ad * ad * ad;
        minf = (ad > minf) ? ad : minf;
    }

    m2 = sqrt(m2);
    m3 = pow(m3, 1.0 / 3.0);

    out4[0] = m1;
    out4[1] = m2;
    out4[2] = m3;
    out4[3] = minf;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rvv_seed_l123_linf_diff_f64(const double *restrict x, const double *restrict y, int n, double *restrict out4)
{
    double fabs(double);
    double sqrt(double);
    double pow(double, double);

    double m1 = 0.0, m2 = 0.0, m3 = 0.0, minf = 0.0;

    if (n <= 0) {
        out4[0] = m1;
        out4[1] = m2;
        out4[2] = m3;
        out4[3] = minf;
        return;
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vsum_abs = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum_sq = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum_cu = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vmax_abs = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(n - i));
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vd = __riscv_vfsub_vv_f64m1(vx, vy, vl);
        vfloat64m1_t vad = __riscv_vfabs_v_f64m1(vd, vl);

        vsum_abs = __riscv_vfadd_vv_f64m1_tu(vsum_abs, vsum_abs, vad, vl);

        vfloat64m1_t vd2 = __riscv_vfmul_vv_f64m1(vd, vd, vl);
        vsum_sq = __riscv_vfadd_vv_f64m1_tu(vsum_sq, vsum_sq, vd2, vl);

        vfloat64m1_t vad2 = __riscv_vfmul_vv_f64m1(vad, vad, vl);
        vfloat64m1_t vad3 = __riscv_vfmul_vv_f64m1(vad2, vad, vl);
        vsum_cu = __riscv_vfadd_vv_f64m1_tu(vsum_cu, vsum_cu, vad3, vl);

        vmax_abs = __riscv_vfmax_vv_f64m1_tu(vmax_abs, vmax_abs, vad, vl);

        i += (int)vl;
    }

    (void)__riscv_vsetvl_e64m1(vlmax);
    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    vfloat64m1_t r1 = __riscv_vfredusum_vs_f64m1_f64m1(vsum_abs, vzero, vlmax);
    vfloat64m1_t r2 = __riscv_vfredusum_vs_f64m1_f64m1(vsum_sq, vzero, vlmax);
    vfloat64m1_t r3 = __riscv_vfredusum_vs_f64m1_f64m1(vsum_cu, vzero, vlmax);
    vfloat64m1_t r4 = __riscv_vfredmax_vs_f64m1_f64m1(vmax_abs, vzero, vlmax);

    __riscv_vse64_v_f64m1(&m1, r1, 1);
    __riscv_vse64_v_f64m1(&m2, r2, 1);
    __riscv_vse64_v_f64m1(&m3, r3, 1);
    __riscv_vse64_v_f64m1(&minf, r4, 1);

    m2 = sqrt(m2);
    m3 = pow(m3, 1.0 / 3.0);

    out4[0] = m1;
    out4[1] = m2;
    out4[2] = m3;
    out4[3] = minf;
}
