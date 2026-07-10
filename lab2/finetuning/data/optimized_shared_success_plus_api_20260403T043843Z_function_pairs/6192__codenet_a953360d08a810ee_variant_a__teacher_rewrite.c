/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6192
 * Dataset record id: teacher::codenet_a953360d08a810ee_variant_a::whitelist_strict_v1
 * sample_id: codenet_a953360d08a810ee_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
double integrate_clamped_strided(const double *x, const double *y, int n, int stride, double y_min, double y_max) {
    if (x == 0 || y == 0 || n < 2 || stride <= 0) {
        return 0.0;
    }

    double total = 0.0;
    for (int i = 1; i < n; ++i) {
        int i0 = (i - 1) * stride;
        int i1 = i * stride;

        double x0 = x[i0];
        double x1 = x[i1];
        double v0 = y[i0];
        double v1 = y[i1];

        if (v0 < y_min) {
            v0 = y_min;
        } else if (v0 > y_max) {
            v0 = y_max;
        }

        if (v1 < y_min) {
            v1 = y_min;
        } else if (v1 > y_max) {
            v1 = y_max;
        }

        double dx = x1 - x0;
        if (dx <= 0.0) {
            continue;
        }

        double area = 0.5 * (v0 + v1) * dx;
        if (area > 0.0) {
            total += area;
        } else {
            total += area * 0.25;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double integrate_clamped_strided(const double *x, const double *y, int n, int stride, double y_min, double y_max)
{
    if (x == 0 || y == 0 || n < 2 || stride <= 0) {
        return 0.0;
    }

    const int edges = n - 1;
    const long byte_stride = (long)stride * (long)sizeof(double);

    const size_t vlmax = __riscv_vsetvl_e64m1((size_t)-1);
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    int base = 0;
    while (base < edges) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(edges - base));

        const double *x0p = x + (size_t)base * (size_t)stride;
        const double *x1p = x0p + stride;
        const double *y0p = y + (size_t)base * (size_t)stride;
        const double *y1p = y0p + stride;

        vfloat64m1_t vx0 = __riscv_vlse64_v_f64m1(x0p, byte_stride, vl);
        vfloat64m1_t vx1 = __riscv_vlse64_v_f64m1(x1p, byte_stride, vl);
        vfloat64m1_t vy0 = __riscv_vlse64_v_f64m1(y0p, byte_stride, vl);
        vfloat64m1_t vy1 = __riscv_vlse64_v_f64m1(y1p, byte_stride, vl);

        vfloat64m1_t vymin_v = __riscv_vfmv_v_f_f64m1(y_min, vl);
        vfloat64m1_t vymax_v = __riscv_vfmv_v_f_f64m1(y_max, vl);

        vbool64_t m0_lt = __riscv_vmflt_vf_f64m1_b64(vy0, y_min, vl);
        vy0 = __riscv_vmerge_vvm_f64m1(vy0, vymin_v, m0_lt, vl);
        vbool64_t m0_gt = __riscv_vmfgt_vf_f64m1_b64(vy0, y_max, vl);
        vy0 = __riscv_vmerge_vvm_f64m1(vy0, vymax_v, m0_gt, vl);

        vbool64_t m1_lt = __riscv_vmflt_vf_f64m1_b64(vy1, y_min, vl);
        vy1 = __riscv_vmerge_vvm_f64m1(vy1, vymin_v, m1_lt, vl);
        vbool64_t m1_gt = __riscv_vmfgt_vf_f64m1_b64(vy1, y_max, vl);
        vy1 = __riscv_vmerge_vvm_f64m1(vy1, vymax_v, m1_gt, vl);

        vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vx1, vx0, vl);
        vbool64_t m_dxle = __riscv_vmfle_vf_f64m1_b64(vdx, 0.0, vl);

        vfloat64m1_t vsum = __riscv_vfadd_vv_f64m1(vy0, vy1, vl);
        vfloat64m1_t vavg = __riscv_vfmul_vf_f64m1(vsum, 0.5, vl);
        vfloat64m1_t varea = __riscv_vfmul_vv_f64m1(vavg, vdx, vl);

        vfloat64m1_t vcontrib = __riscv_vfmul_vf_f64m1(varea, 0.25, vl);
        vbool64_t m_areapos = __riscv_vmfgt_vf_f64m1_b64(varea, 0.0, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, varea, m_areapos, vl);

        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        vcontrib = __riscv_vmerge_vvm_f64m1(vcontrib, vzero, m_dxle, vl);
        vacc = __riscv_vfadd_vv_f64m1(vacc, vcontrib, vl);

        base += (int)vl;
    }

    vfloat64m1_t z = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vs = __riscv_vfredusum_vs_f64m1_f64m1(vacc, z, vlmax);
    double total = 0.0;
    __riscv_vse64_v_f64m1(&total, vs, 1);
    return total;
}
