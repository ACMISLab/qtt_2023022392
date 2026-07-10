/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5168
 * Dataset record id: teacher::codenet_cc86a4f728901425_variant_a::grounded_direct_v1
 * sample_id: codenet_cc86a4f728901425_variant_a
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
int point_in_polygon_strided(const double *vertices, int vertex_count, int stride, double xp, double yp) {
    if (!vertices || vertex_count < 3 || stride < 2) {
        return 0;
    }

    int crossings = 0;
    int prev_base = (vertex_count - 1) * stride;

    for (int i = 0; i < vertex_count; ++i) {
        int cur_base = i * stride;
        double xi = vertices[cur_base];
        double yi = vertices[cur_base + 1];
        double xj = vertices[prev_base];
        double yj = vertices[prev_base + 1];

        if ((yi > yp) != (yj > yp)) {
            double x_hit = xj + (yp - yj) * (xi - xj) / (yi - yj);
            if (xp <= x_hit) {
                crossings += 1;
            }
        }

        prev_base = cur_base;
    }

    return crossings & 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int point_in_polygon_strided(const double *vertices, int vertex_count, int stride, double xp, double yp)
{
    if (!vertices || vertex_count < 3 || stride < 2) {
        return 0;
    }

    int crossings = 0;
    int prev_base = (vertex_count - 1) * stride;

    {
        int cur_base = 0;
        double xi = vertices[cur_base];
        double yi = vertices[cur_base + 1];
        double xj = vertices[prev_base];
        double yj = vertices[prev_base + 1];

        if ((yi > yp) != (yj > yp)) {
            double x_hit = xj + (yp - yj) * (xi - xj) / (yi - yj);
            if (xp <= x_hit) {
                crossings += 1;
            }
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(double);

    for (int i = 1; i < vertex_count; ) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(vertex_count - i));

        const double *cur_x = vertices + (ptrdiff_t)i * (ptrdiff_t)stride;
        const double *cur_y = cur_x + 1;
        const double *prev_x = vertices + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride;
        const double *prev_y = prev_x + 1;

        vfloat64m1_t vxi = __riscv_vlse64_v_f64m1(cur_x, byte_stride, vl);
        vfloat64m1_t vyi = __riscv_vlse64_v_f64m1(cur_y, byte_stride, vl);
        vfloat64m1_t vxj = __riscv_vlse64_v_f64m1(prev_x, byte_stride, vl);
        vfloat64m1_t vyj = __riscv_vlse64_v_f64m1(prev_y, byte_stride, vl);

        vbool64_t myi = __riscv_vmfgt_vf_f64m1_b64(vyi, yp, vl);
        vbool64_t myj = __riscv_vmfgt_vf_f64m1_b64(vyj, yp, vl);
        vbool64_t mcross = __riscv_vmxor_mm_b64(myi, myj, vl);

        vfloat64m1_t vdx = __riscv_vfsub_vv_f64m1(vxi, vxj, vl);
        vfloat64m1_t vyp_minus_yj = __riscv_vfsub_vf_f64m1(vyj, yp, vl);
        vyp_minus_yj = __riscv_vfmul_vf_f64m1(vyp_minus_yj, -1.0, vl);
        vfloat64m1_t vdy = __riscv_vfsub_vv_f64m1(vyi, vyj, vl);
        vfloat64m1_t vnum = __riscv_vfmul_vv_f64m1(vyp_minus_yj, vdx, vl);
        vfloat64m1_t vfrac = __riscv_vfdiv_vv_f64m1(vnum, vdy, vl);
        vfloat64m1_t vx_hit = __riscv_vfadd_vv_f64m1(vxj, vfrac, vl);

        vbool64_t mxhit = __riscv_vmfge_vf_f64m1_b64(vx_hit, xp, vl);
        vbool64_t minc = __riscv_vmand_mm_b64(mcross, mxhit, vl);
        crossings += (int)__riscv_vcpop_m_b64(minc, vl);

        i += (int)vl;
    }

    return crossings & 1;
}
