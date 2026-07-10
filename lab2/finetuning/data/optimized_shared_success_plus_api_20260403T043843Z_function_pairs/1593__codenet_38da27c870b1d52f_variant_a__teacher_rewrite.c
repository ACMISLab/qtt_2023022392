/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1593
 * Dataset record id: teacher::codenet_38da27c870b1d52f_variant_a::grounded_direct_v1
 * sample_id: codenet_38da27c870b1d52f_variant_a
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
int classify_points_raycast_strided(const float *poly_xy, int vertex_count,
                                    const float *query_xy, int query_count,
                                    int query_stride, float eps,
                                    unsigned char *labels) {
    if (!poly_xy || !query_xy || !labels || vertex_count < 3 || query_count <= 0 || query_stride < 2) {
        return 0;
    }

    int inside_or_on = 0;
    for (int q = 0; q < query_count; ++q) {
        const float *qp = query_xy + q * query_stride;
        float px = qp[0];
        float py = qp[1];
        int inside = 0;
        int on_edge = 0;

        for (int i = 0, j = vertex_count - 1; i < vertex_count; j = i, ++i) {
            float ax = poly_xy[2 * j] - px;
            float ay = poly_xy[2 * j + 1] - py;
            float bx = poly_xy[2 * i] - px;
            float by = poly_xy[2 * i + 1] - py;

            if (ay > by) {
                float tx = ax, ty = ay;
                ax = bx;
                ay = by;
                bx = tx;
                by = ty;
            }

            float cross = ax * by - ay * bx;
            float dot = ax * bx + ay * by;
            float abs_cross = cross < 0.0f ? -cross : cross;

            if (abs_cross <= eps && dot <= eps) {
                on_edge = 1;
                break;
            }

            if (ay <= 0.0f && 0.0f < by && cross < 0.0f) {
                inside = !inside;
            }
        }

        labels[q] = (unsigned char)(on_edge ? 2 : (inside ? 1 : 0));
        if (labels[q] != 0) {
            inside_or_on += 1;
        }
    }

    return inside_or_on;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_points_raycast_strided(const float *poly_xy, int vertex_count, const float *query_xy, int query_count, int query_stride, float eps, unsigned char *labels)
{
    if (!poly_xy || !query_xy || !labels || vertex_count < 3 || query_count <= 0 || query_stride < 2) {
        return 0;
    }

    float c_arr[vertex_count];
    float kpx_arr[vertex_count];
    float kpy_arr[vertex_count];
    float base_arr[vertex_count];
    float sumx_arr[vertex_count];
    float sumy_arr[vertex_count];
    float ylow_arr[vertex_count];
    float yhigh_arr[vertex_count];

    for (int i = 0, j = vertex_count - 1; i < vertex_count; j = i, ++i) {
        float xj = poly_xy[2 * j];
        float yj = poly_xy[2 * j + 1];
        float xi = poly_xy[2 * i];
        float yi = poly_xy[2 * i + 1];

        float x0, y0, x1, y1;
        if (yj <= yi) {
            x0 = xj; y0 = yj;
            x1 = xi; y1 = yi;
        } else {
            x0 = xi; y0 = yi;
            x1 = xj; y1 = yj;
        }

        c_arr[i] = x0 * y1 - y0 * x1;
        kpy_arr[i] = x1 - x0;
        kpx_arr[i] = y0 - y1;

        base_arr[i] = x0 * x1 + y0 * y1;
        sumx_arr[i] = x0 + x1;
        sumy_arr[i] = y0 + y1;

        ylow_arr[i] = y0;
        yhigh_arr[i] = y1;
    }

    int inside_or_on = 0;
    ptrdiff_t q_stride_bytes = (ptrdiff_t)query_stride * (ptrdiff_t)sizeof(float);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)query_count);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vz_u32 = __riscv_vmv_v_x_u32m1(0, vlmax);
    vbool32_t vfalse = __riscv_vmsne_vx_u32m1_b32(vz_u32, 0, vlmax);

    vint32m1_t vcount = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vone_i32 = __riscv_vmv_v_x_i32m1(1, vlmax);

    for (int q = 0; q < query_count; q += (int)vlmax) {
        size_t remaining = (size_t)query_count - (size_t)q;
        vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);

        const float *qbase = query_xy + (ptrdiff_t)q * (ptrdiff_t)query_stride;
        vfloat32m1_t vpx = __riscv_vlse32_v_f32m1_m(active, qbase, q_stride_bytes, vlmax);
        vfloat32m1_t vpy = __riscv_vlse32_v_f32m1_m(active, qbase + 1, q_stride_bytes, vlmax);

        vfloat32m1_t vqsq = __riscv_vfadd_vv_f32m1(__riscv_vfmul_vv_f32m1(vpx, vpx, vlmax), __riscv_vfmul_vv_f32m1(vpy, vpy, vlmax), vlmax);
        vfloat32m1_t vneg_py = __riscv_vfmul_vf_f32m1(vpy, -1.0f, vlmax);

        vbool32_t inside = vfalse;
        vbool32_t on_edge = vfalse;

        for (int i = 0; i < vertex_count; ++i) {
            float c = c_arr[i];
            float kpx = kpx_arr[i];
            float kpy = kpy_arr[i];
            float base = base_arr[i];
            float sumx = sumx_arr[i];
            float sumy = sumy_arr[i];
            float ylow = ylow_arr[i];
            float yhigh = yhigh_arr[i];

            vfloat32m1_t vcross = __riscv_vfadd_vf_f32m1(__riscv_vfadd_vv_f32m1(__riscv_vfmul_vf_f32m1(vpy, kpy, vlmax), __riscv_vfmul_vf_f32m1(vpx, kpx, vlmax), vlmax), c, vlmax);
            vfloat32m1_t vdot = __riscv_vfadd_vf_f32m1(vqsq, base, vlmax);
            vdot = __riscv_vfadd_vv_f32m1(vdot, __riscv_vfmul_vf_f32m1(vpx, -sumx, vlmax), vlmax);
            vdot = __riscv_vfadd_vv_f32m1(vdot, __riscv_vfmul_vf_f32m1(vpy, -sumy, vlmax), vlmax);

            vfloat32m1_t vay = __riscv_vfadd_vf_f32m1(vneg_py, ylow, vlmax);
            vfloat32m1_t vby = __riscv_vfadd_vf_f32m1(vneg_py, yhigh, vlmax);

            vbool32_t m_edge = __riscv_vmand_mm_b32(__riscv_vmfle_vf_f32m1_b32(__riscv_vfabs_v_f32m1(vcross, vlmax), eps, vlmax), __riscv_vmfle_vf_f32m1_b32(vdot, eps, vlmax), vlmax);
            m_edge = __riscv_vmand_mm_b32(m_edge, active, vlmax);
            on_edge = __riscv_vmor_mm_b32(on_edge, m_edge, vlmax);

            vbool32_t m_in = __riscv_vmand_mm_b32(__riscv_vmfle_vf_f32m1_b32(vay, 0.0f, vlmax), __riscv_vmfgt_vf_f32m1_b32(vby, 0.0f, vlmax), vlmax);
            m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmflt_vf_f32m1_b32(vcross, 0.0f, vlmax), vlmax);
            m_in = __riscv_vmand_mm_b32(m_in, active, vlmax);
            inside = __riscv_vmxor_mm_b32(inside, m_in, vlmax);
        }

        vbool32_t nonzero = __riscv_vmand_mm_b32(__riscv_vmor_mm_b32(on_edge, inside, vlmax), active, vlmax);
        vcount = __riscv_vadd_vv_i32m1_m(nonzero, vcount, vone_i32, vlmax);

        vuint8mf4_t vlabel = __riscv_vmv_v_x_u8mf4(0, vlmax);
        vuint8mf4_t vone8 = __riscv_vmv_v_x_u8mf4(1, vlmax);
        vuint8mf4_t vtwo8 = __riscv_vmv_v_x_u8mf4(2, vlmax);
        vlabel = __riscv_vadd_vv_u8mf4_m(inside, vlabel, vone8, vlmax);
        vuint8mf4_t vdelta = __riscv_vsub_vv_u8mf4(vtwo8, vlabel, vlmax);
        vlabel = __riscv_vadd_vv_u8mf4_m(on_edge, vlabel, vdelta, vlmax);
        __riscv_vse8_v_u8mf4_m(active, labels + q, vlabel, vlmax);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vcount, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    inside_or_on = __riscv_vmv_x_s_i32m1_i32(vred);
    return inside_or_on;
}
