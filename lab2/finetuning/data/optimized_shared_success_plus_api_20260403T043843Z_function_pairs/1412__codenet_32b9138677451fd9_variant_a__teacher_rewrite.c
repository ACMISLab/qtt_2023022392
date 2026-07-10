/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1412
 * Dataset record id: teacher::codenet_32b9138677451fd9_variant_a::grounded_direct_v1
 * sample_id: codenet_32b9138677451fd9_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
int blend_sorted_strides(const int *b, int nb, const int *c, int nc, int stride, int *dst, int dst_len) {
    if (!b || !c || !dst || nb <= 0 || nc <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    int b_sorted = 1;
    for (int i = 0; i + 1 < nb; ++i) {
        if (b[i] > b[i + 1]) {
            b_sorted = 0;
            break;
        }
    }

    int c_sorted = 1;
    for (int i = 0; i + 1 < nc; ++i) {
        if (c[i] > c[i + 1]) {
            c_sorted = 0;
            break;
        }
    }

    int weight = (b_sorted && c_sorted) ? 2 : 1;
    int total = 0;
    int bi = 0;
    int ci = 0;

    for (int k = 0; k < dst_len; ++k) {
        if (bi >= nb && ci >= nc) {
            break;
        }

        int bv = (bi < nb) ? *(b + bi) : b[nb - 1];
        int cv = (ci < nc) ? *(c + ci) : c[nc - 1];
        int diff = bv - cv;

        if (diff >= 0) {
            dst[k] += weight * diff;
        } else {
            dst[k] += -diff;
        }

        if (dst[k] < 0) {
            dst[k] = 0;
        }

        total += dst[k];
        bi += stride;
        ci += (stride > 1) ? (stride - 1) : 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int blend_sorted_strides(const int *b, int nb, const int *c, int nc, int stride, int *dst, int dst_len)
{
    if (!b || !c || !dst || nb <= 0 || nc <= 0 || stride <= 0 || dst_len <= 0) {
        return 0;
    }

    int b_sorted = 1;
    for (int i = 0; i + 1 < nb; ++i) {
        if (b[i] > b[i + 1]) {
            b_sorted = 0;
            break;
        }
    }

    int c_sorted = 1;
    for (int i = 0; i + 1 < nc; ++i) {
        if (c[i] > c[i + 1]) {
            c_sorted = 0;
            break;
        }
    }

    int weight = (b_sorted && c_sorted) ? 2 : 1;
    int c_step = (stride > 1) ? (stride - 1) : 1;

    int steps_b = (nb + stride - 1) / stride;
    int steps_c = (nc + c_step - 1) / c_step;
    int max_steps = (steps_b > steps_c) ? steps_b : steps_c;
    int iterations = (dst_len < max_steps) ? dst_len : max_steps;
    if (iterations <= 0) {
        return 0;
    }

    const ptrdiff_t b_byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const ptrdiff_t c_byte_stride = (ptrdiff_t)c_step * (ptrdiff_t)sizeof(int32_t);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vb_last = __riscv_vmv_v_x_i32m1((int32_t)b[nb - 1], vlmax);
    const vint32m1_t vc_last = __riscv_vmv_v_x_i32m1((int32_t)c[nc - 1], vlmax);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int step = 0; step < iterations; step += (int)vlmax) {
        int rem = iterations - step;
        vbool32_t m_k = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)step, vlmax);

        vbool32_t m_bstep = __riscv_vmsltu_vx_u32m1_b32(vk, (uint32_t)steps_b, vlmax);
        vbool32_t m_b = __riscv_vmand_mm_b32(m_k, m_bstep, vlmax);
        const int32_t *b_base = (const int32_t *)b;
        if (step < steps_b) {
            b_base = (const int32_t *)(b + (ptrdiff_t)step * (ptrdiff_t)stride);
        }
        vint32m1_t vb_load = __riscv_vlse32_v_i32m1_m(m_b, b_base, b_byte_stride, vlmax);
        vb_load = __riscv_vmerge_vvm_i32m1(vzero, vb_load, m_b, vlmax);
        vint32m1_t vbv = __riscv_vmerge_vvm_i32m1(vb_last, vb_load, m_b, vlmax);

        vbool32_t m_cstep = __riscv_vmsltu_vx_u32m1_b32(vk, (uint32_t)steps_c, vlmax);
        vbool32_t m_c = __riscv_vmand_mm_b32(m_k, m_cstep, vlmax);
        const int32_t *c_base = (const int32_t *)c;
        if (step < steps_c) {
            c_base = (const int32_t *)(c + (ptrdiff_t)step * (ptrdiff_t)c_step);
        }
        vint32m1_t vc_load = __riscv_vlse32_v_i32m1_m(m_c, c_base, c_byte_stride, vlmax);
        vc_load = __riscv_vmerge_vvm_i32m1(vzero, vc_load, m_c, vlmax);
        vint32m1_t vcv = __riscv_vmerge_vvm_i32m1(vc_last, vc_load, m_c, vlmax);

        vint32m1_t vdst = __riscv_vle32_v_i32m1_m(m_k, (const int32_t *)(dst + step), vlmax);
        vdst = __riscv_vmerge_vvm_i32m1(vzero, vdst, m_k, vlmax);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vbv, vcv, vlmax);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vlmax);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vlmax);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vlmax);

        vint32m1_t vadd = vabs;
        if (weight == 2) {
            vint32m1_t vpos = __riscv_vmax_vx_i32m1(vdiff, 0, vlmax);
            vadd = __riscv_vadd_vv_i32m1(vadd, vpos, vlmax);
        }

        vint32m1_t vval = __riscv_vadd_vv_i32m1(vdst, vadd, vlmax);
        vval = __riscv_vmax_vx_i32m1(vval, 0, vlmax);
        vval = __riscv_vmerge_vvm_i32m1(vzero, vval, m_k, vlmax);

        __riscv_vse32_v_i32m1_m(m_k, (int32_t *)(dst + step), vval, vlmax);
        vtotal = __riscv_vadd_vv_i32m1(vtotal, vval, vlmax);
    }

    vint32m1_t vtotal_red = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal_red);
}
