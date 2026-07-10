/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1506
 * Dataset record id: teacher::codenet_35e5c5190f2aaeae_variant_a::grounded_direct_v1
 * sample_id: codenet_35e5c5190f2aaeae_variant_a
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
int point_in_convex_polygon_strided(const double *xy, int vertex_count, int stride, double px, double py) {
    if (!xy || vertex_count < 3 || stride < 2) {
        return 0;
    }

    int pos_count = 0;
    int neg_count = 0;
    double cross_sum = 0.0;

    for (int i = 0; i < vertex_count; ++i) {
        int j = i + 1;
        if (j == vertex_count) {
            j = 0;
        }

        int base_i = i * stride;
        int base_j = j * stride;

        double x1 = xy[base_i];
        double y1 = xy[base_i + 1];
        double x2 = xy[base_j];
        double y2 = xy[base_j + 1];

        double cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1);
        cross_sum += cross;

        if (cross > 1e-12) {
            pos_count += 1;
        } else if (cross < -1e-12) {
            neg_count += 1;
        }
    }

    if (pos_count > 0 && neg_count > 0) {
        return 0;
    }

    if (cross_sum == 0.0 && pos_count == 0 && neg_count == 0) {
        return 0;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int point_in_convex_polygon_strided(const double *xy, int vertex_count, int stride, double px, double py)
{
    if (!xy || vertex_count < 3 || stride < 2) {
        return 0;
    }

    const int limit = vertex_count - 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)limit);
    vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vuint64m1_t vpos = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vneg = __riscv_vmv_v_x_u64m1(0, vlmax);

    vfloat64m1_t vpx = __riscv_vfmv_v_f_f64m1(px, vlmax);
    vfloat64m1_t vpy = __riscv_vfmv_v_f_f64m1(py, vlmax);

    int i = 0;
    while (i < limit) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - i));

        const double *p1 = xy + (ptrdiff_t)i * (ptrdiff_t)stride;
        const double *p2 = xy + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride;

        vfloat64m1_t x1 = __riscv_vlse64_v_f64m1(p1, byte_stride, vl);
        vfloat64m1_t y1 = __riscv_vlse64_v_f64m1(p1 + 1, byte_stride, vl);
        vfloat64m1_t x2 = __riscv_vlse64_v_f64m1(p2, byte_stride, vl);
        vfloat64m1_t y2 = __riscv_vlse64_v_f64m1(p2 + 1, byte_stride, vl);

        vfloat64m1_t dx = __riscv_vfsub_vv_f64m1(x2, x1, vl);
        vfloat64m1_t dy = __riscv_vfsub_vv_f64m1(y2, y1, vl);
        vfloat64m1_t py_minus_y1 = __riscv_vfsub_vv_f64m1(vpy, y1, vl);
        vfloat64m1_t px_minus_x1 = __riscv_vfsub_vv_f64m1(vpx, x1, vl);

        vfloat64m1_t term_a = __riscv_vfmul_vv_f64m1(dx, py_minus_y1, vl);
        vfloat64m1_t term_b = __riscv_vfmul_vv_f64m1(dy, px_minus_x1, vl);
        vfloat64m1_t cross = __riscv_vfsub_vv_f64m1(term_a, term_b, vl);

        vsum = __riscv_vfadd_vv_f64m1(vsum, cross, vl);

        vbool64_t mpos = __riscv_vmfgt_vf_f64m1_b64(cross, 1e-12, vl);
        vbool64_t mneg = __riscv_vmflt_vf_f64m1_b64(cross, -1e-12, vl);

        vuint64m1_t z64 = __riscv_vmv_v_x_u64m1(0, vl);
        vuint64m1_t inc_pos = __riscv_vmerge_vxm_u64m1(z64, 1, mpos, vl);
        vuint64m1_t inc_neg = __riscv_vmerge_vxm_u64m1(z64, 1, mneg, vl);

        vpos = __riscv_vadd_vv_u64m1(vpos, inc_pos, vl);
        vneg = __riscv_vadd_vv_u64m1(vneg, inc_neg, vl);

        i += (int)vl;
    }

    vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    vfloat64m1_t vsum_red = __riscv_vfredosum_vs_f64m1_f64m1(vsum, vzero, vlmax);
    double cross_sum = __riscv_vfmv_f_s_f64m1_f64(vsum_red);

    vuint64m1_t vzero_u64 = __riscv_vmv_v_x_u64m1(0, vlmax);
    vuint64m1_t vpos_red = __riscv_vredsum_vs_u64m1_u64m1(vpos, vzero_u64, vlmax);
    vuint64m1_t vneg_red = __riscv_vredsum_vs_u64m1_u64m1(vneg, vzero_u64, vlmax);

    int pos_count = (int)__riscv_vmv_x_s_u64m1_u64(vpos_red);
    int neg_count = (int)__riscv_vmv_x_s_u64m1_u64(vneg_red);

    const int last = vertex_count - 1;
    const double x1s = xy[last * stride];
    const double y1s = xy[last * stride + 1];
    const double x2s = xy[0];
    const double y2s = xy[1];
    const double cross_last = (x2s - x1s) * (py - y1s) - (y2s - y1s) * (px - x1s);
    cross_sum += cross_last;

    if (cross_last > 1e-12) {
        pos_count += 1;
    } else if (cross_last < -1e-12) {
        neg_count += 1;
    }

    if (pos_count > 0 && neg_count > 0) {
        return 0;
    }

    if (cross_sum == 0.0 && pos_count == 0 && neg_count == 0) {
        return 0;
    }

    return 1;
}
