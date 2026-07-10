/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0447
 * Dataset record id: teacher::codenet_0a75eef967f27391_variant_a::grounded_direct_v1
 * sample_id: codenet_0a75eef967f27391_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int classify_point_parity_strided(const double *xy, int vertex_count, int stride,
                                  double px, double py, double *avg_cross_mag) {
    if (avg_cross_mag) {
        *avg_cross_mag = 0.0;
    }
    if (!xy || vertex_count < 3 || stride < 2) {
        return 0;
    }

    int inside = 0;
    double cross_sum = 0.0;

    for (int i = 0; i < vertex_count; ++i) {
        int j = i + 1;
        if (j == vertex_count) {
            j = 0;
        }

        const double *a_ptr = xy + i * stride;
        const double *b_ptr = xy + j * stride;

        double ax = a_ptr[0] - px;
        double ay = a_ptr[1] - py;
        double bx = b_ptr[0] - px;
        double by = b_ptr[1] - py;

        double cross = ax * by - ay * bx;
        double dot = ax * bx + ay * by;
        cross_sum += (cross >= 0.0) ? cross : -cross;

        if (cross == 0.0 && dot <= 0.0) {
            if (avg_cross_mag) {
                *avg_cross_mag = cross_sum / (double)(i + 1);
            }
            return 1;
        }

        if (ay > by) {
            double tx = ax;
            double ty = ay;
            ax = bx;
            ay = by;
            bx = tx;
            by = ty;
            cross = ax * by - ay * bx;
        }

        if (ay <= 0.0 && by > 0.0 && cross < 0.0) {
            inside ^= 1;
        }
    }

    if (avg_cross_mag) {
        *avg_cross_mag = cross_sum / (double)vertex_count;
    }
    return inside;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_point_parity_strided(const double *xy, int vertex_count, int stride, double px, double py, double *avg_cross_mag)
{
    if (avg_cross_mag) {
        *avg_cross_mag = 0.0;
    }
    if (!xy || vertex_count < 3 || stride < 2) {
        return 0;
    }

    int inside = 0;
    double cross_sum = 0.0;

    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    int i = 0;
    for (; i + 1 < vertex_count;) {
        int remaining = (vertex_count - 1) - i;
        size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);

        const double *a_ptr = xy + (ptrdiff_t)i * (ptrdiff_t)stride;
        const double *b_ptr = a_ptr + stride;

        vfloat64m1_t ax = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(a_ptr + 0, stride_bytes, vl), px, vl);
        vfloat64m1_t ay = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(a_ptr + 1, stride_bytes, vl), py, vl);
        vfloat64m1_t bx = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(b_ptr + 0, stride_bytes, vl), px, vl);
        vfloat64m1_t by = __riscv_vfsub_vf_f64m1(__riscv_vlse64_v_f64m1(b_ptr + 1, stride_bytes, vl), py, vl);

        vfloat64m1_t cross =
            __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(ax, by, vl), __riscv_vfmul_vv_f64m1(ay, bx, vl), vl);
        vfloat64m1_t dot =
            __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(ax, bx, vl), __riscv_vfmul_vv_f64m1(ay, by, vl), vl);

        vbool64_t m_on_edge = __riscv_vmand_mm_b64(__riscv_vmfeq_vf_f64m1_b64(cross, 0.0, vl),
                                                   __riscv_vmfle_vf_f64m1_b64(dot, 0.0, vl), vl);
        if (__riscv_vcpop_m_b64(m_on_edge, vl) != 0) {
            break;
        }

        vfloat64m1_t vabs = __riscv_vfabs_v_f64m1(cross, vl);
        vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(cross_sum, vl);
        vacc = __riscv_vfredosum_vs_f64m1_f64m1(vabs, vacc, vl);
        cross_sum = __riscv_vfmv_f_s_f64m1_f64(vacc);

        vfloat64m1_t ay_sorted = __riscv_vfmin_vv_f64m1(ay, by, vl);
        vfloat64m1_t by_sorted = __riscv_vfmax_vv_f64m1(ay, by, vl);

        vbool64_t m_swap = __riscv_vmfgt_vv_f64m1_b64(ay, by, vl);
        vbool64_t m_cross_neg = __riscv_vmflt_vf_f64m1_b64(cross, 0.0, vl);
        vbool64_t m_cross_pos = __riscv_vmfgt_vf_f64m1_b64(cross, 0.0, vl);
        vbool64_t m_cross1_neg =
            __riscv_vmor_mm_b64(__riscv_vmand_mm_b64(m_swap, m_cross_pos, vl),
                                __riscv_vmand_mm_b64(__riscv_vmnot_m_b64(m_swap, vl), m_cross_neg, vl), vl);

        vbool64_t m_crossing =
            __riscv_vmand_mm_b64(__riscv_vmand_mm_b64(__riscv_vmfle_vf_f64m1_b64(ay_sorted, 0.0, vl),
                                                      __riscv_vmfgt_vf_f64m1_b64(by_sorted, 0.0, vl), vl),
                                 m_cross1_neg, vl);
        inside ^= (int)(__riscv_vcpop_m_b64(m_crossing, vl) & 1UL);

        i += (int)vl;
    }

    for (; i < vertex_count; ++i) {
        int j = i + 1;
        if (j == vertex_count) {
            j = 0;
        }

        const double *a_ptr = xy + i * stride;
        const double *b_ptr = xy + j * stride;

        double ax = a_ptr[0] - px;
        double ay = a_ptr[1] - py;
        double bx = b_ptr[0] - px;
        double by = b_ptr[1] - py;

        double cross = ax * by - ay * bx;
        double dot = ax * bx + ay * by;
        cross_sum += (cross >= 0.0) ? cross : -cross;

        if (cross == 0.0 && dot <= 0.0) {
            if (avg_cross_mag) {
                *avg_cross_mag = cross_sum / (double)(i + 1);
            }
            return 1;
        }

        if (ay > by) {
            double tx = ax;
            double ty = ay;
            ax = bx;
            ay = by;
            bx = tx;
            by = ty;
            cross = ax * by - ay * bx;
        }

        if (ay <= 0.0 && by > 0.0 && cross < 0.0) {
            inside ^= 1;
        }
    }

    if (avg_cross_mag) {
        *avg_cross_mag = cross_sum / (double)vertex_count;
    }
    return inside;
}
