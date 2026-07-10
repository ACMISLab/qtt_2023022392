/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2172
 * Dataset record id: teacher::codenet_4ed7da9c581f85e8_variant_a::grounded_direct_v1
 * sample_id: codenet_4ed7da9c581f85e8_variant_a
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
int score_segment_gate_hits(const double *segments, int count, int seg_stride,
                            double gate_x0, double gate_y0,
                            double gate_x1, double gate_y1,
                            double *scores, double *total_score) {
    if (segments == 0 || scores == 0 || total_score == 0 || count <= 0 || seg_stride < 4) {
        return -1;
    }

    double gx = gate_x1 - gate_x0;
    double gy = gate_y1 - gate_y0;
    double sum = 0.0;
    int hits = 0;

    for (int i = 0; i < count; ++i) {
        const double *seg = segments + i * seg_stride;
        double ax = seg[0];
        double ay = seg[1];
        double bx = seg[2];
        double by = seg[3];

        double sx = bx - ax;
        double sy = by - ay;
        double denom = sx * gy - sy * gx;
        double qx = gate_x0 - ax;
        double qy = gate_y0 - ay;

        if (denom > -1e-12 && denom < 1e-12) {
            scores[i] *= 0.5;
            continue;
        }

        double t = (qx * gy - qy * gx) / denom;
        double u = (qx * sy - qy * sx) / denom;

        if (t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0) {
            double len2 = sx * sx + sy * sy;
            double w = (1.0 - u) * (0.25 + len2);
            scores[i] = w;
            sum += w;
            ++hits;
        } else if (u > 0.0) {
            scores[i] *= 0.8;
            if (scores[i] < 1e-10) {
                scores[i] = 0.0;
            }
        } else {
            scores[i] = 0.0;
        }
    }

    *total_score = sum;
    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_segment_gate_hits(const double *segments, int count, int seg_stride, double gate_x0, double gate_y0, double gate_x1, double gate_y1, double *scores, double *total_score)
{
    if (segments == 0 || scores == 0 || total_score == 0 || count <= 0 || seg_stride < 4) {
        return -1;
    }

    double gx = gate_x1 - gate_x0;
    double gy = gate_y1 - gate_y0;
    int hits = 0;

    const ptrdiff_t seg_stride_bytes = (ptrdiff_t)seg_stride * (ptrdiff_t)sizeof(double);
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(count - i));
        const double *base = segments + (size_t)i * (size_t)seg_stride;

        vfloat64m1_t vax = __riscv_vlse64_v_f64m1(base + 0, seg_stride_bytes, vl);
        vfloat64m1_t vay = __riscv_vlse64_v_f64m1(base + 1, seg_stride_bytes, vl);
        vfloat64m1_t vbx = __riscv_vlse64_v_f64m1(base + 2, seg_stride_bytes, vl);
        vfloat64m1_t vby = __riscv_vlse64_v_f64m1(base + 3, seg_stride_bytes, vl);

        vfloat64m1_t vsx = __riscv_vfsub_vv_f64m1(vbx, vax, vl);
        vfloat64m1_t vsy = __riscv_vfsub_vv_f64m1(vby, vay, vl);

        vfloat64m1_t vdenom = __riscv_vfsub_vv_f64m1(__riscv_vfmul_vf_f64m1(vsx, gy, vl),
                                                     __riscv_vfmul_vf_f64m1(vsy, gx, vl), vl);

        vfloat64m1_t vgate_x0 = __riscv_vfmv_v_f_f64m1(gate_x0, vl);
        vfloat64m1_t vgate_y0 = __riscv_vfmv_v_f_f64m1(gate_y0, vl);
        vfloat64m1_t vqx = __riscv_vfsub_vv_f64m1(vgate_x0, vax, vl);
        vfloat64m1_t vqy = __riscv_vfsub_vv_f64m1(vgate_y0, vay, vl);

        vbool64_t m_parallel = __riscv_vmflt_vf_f64m1_b64(__riscv_vfabs_v_f64m1(vdenom, vl), 1e-12, vl);
        vbool64_t m_non_parallel = __riscv_vmnot_m_b64(m_parallel, vl);

        vfloat64m1_t vt = __riscv_vfdiv_vv_f64m1(
            __riscv_vfsub_vv_f64m1(__riscv_vfmul_vf_f64m1(vqx, gy, vl), __riscv_vfmul_vf_f64m1(vqy, gx, vl), vl),
            vdenom, vl);
        vfloat64m1_t vu = __riscv_vfdiv_vv_f64m1(
            __riscv_vfsub_vv_f64m1(__riscv_vfmul_vv_f64m1(vqx, vsy, vl), __riscv_vfmul_vv_f64m1(vqy, vsx, vl), vl),
            vdenom, vl);

        vbool64_t m_hit = __riscv_vmand_mm_b64(__riscv_vmfge_vf_f64m1_b64(vt, 0.0, vl), __riscv_vmfle_vf_f64m1_b64(vt, 1.0, vl), vl);
        m_hit = __riscv_vmand_mm_b64(m_hit, __riscv_vmfge_vf_f64m1_b64(vu, 0.0, vl), vl);
        m_hit = __riscv_vmand_mm_b64(m_hit, __riscv_vmfle_vf_f64m1_b64(vu, 1.0, vl), vl);
        m_hit = __riscv_vmand_mm_b64(m_hit, m_non_parallel, vl);

        vbool64_t m_u_pos = __riscv_vmfgt_vf_f64m1_b64(vu, 0.0, vl);
        m_u_pos = __riscv_vmand_mm_b64(m_u_pos, m_non_parallel, vl);
        m_u_pos = __riscv_vmand_mm_b64(m_u_pos, __riscv_vmnot_m_b64(m_hit, vl), vl);

        vfloat64m1_t vlen2 = __riscv_vfadd_vv_f64m1(__riscv_vfmul_vv_f64m1(vsx, vsx, vl), __riscv_vfmul_vv_f64m1(vsy, vsy, vl), vl);
        vfloat64m1_t vw = __riscv_vfmul_vv_f64m1(
            __riscv_vfsub_vv_f64m1(__riscv_vfmv_v_f_f64m1(1.0, vl), vu, vl),
            __riscv_vfadd_vf_f64m1(vlen2, 0.25, vl), vl);

        vsum = __riscv_vfadd_vv_f64m1_m(m_hit, vsum, vw, vl);
        hits += (int)__riscv_vcpop_m_b64(m_hit, vl);

        vfloat64m1_t vscore_old = __riscv_vle64_v_f64m1(scores + i, vl);
        vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl);
        __riscv_vse64_v_f64m1(scores + i, vzero, vl);

        vfloat64m1_t vscore_u = __riscv_vfmul_vf_f64m1(vscore_old, 0.8, vl);
        __riscv_vse64_v_f64m1_m(m_u_pos, scores + i, vscore_u, vl);
        __riscv_vse64_v_f64m1_m(__riscv_vmflt_vf_f64m1_b64(vscore_u, 1e-10, vl), scores + i, vzero, vl);

        __riscv_vse64_v_f64m1_m(m_hit, scores + i, vw, vl);
        __riscv_vse64_v_f64m1_m(m_parallel, scores + i, __riscv_vfmul_vf_f64m1(vscore_old, 0.5, vl), vl);

        i += (int)vl;
    }

    vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, __riscv_vfmv_v_f_f64m1(0.0, vlmax), vlmax);
    *total_score = __riscv_vfmv_f_s_f64m1_f64(vred);
    return hits;
}
