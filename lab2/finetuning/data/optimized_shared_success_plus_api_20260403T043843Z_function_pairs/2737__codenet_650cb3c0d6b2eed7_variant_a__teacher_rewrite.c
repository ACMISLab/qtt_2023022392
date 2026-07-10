/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2737
 * Dataset record id: teacher::codenet_650cb3c0d6b2eed7_variant_a::grounded_direct_v1
 * sample_id: codenet_650cb3c0d6b2eed7_variant_a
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
int analyze_dual_stride_trend(const float *l, const float *r, int len, int stride, float bias, float *score)
{
    if (l == 0 || r == 0 || score == 0 || len <= 1 || stride <= 0 || stride >= len) {
        return 0;
    }

    float s = 0.0f;
    int consistent = 0;

    for (int i = stride; i < len; ++i) {
        float dl = l[i] - l[i - stride];
        float dr = r[i] - r[i - stride];

        if (dl > 0.0f && dr > 0.0f) {
            s += dl + dr + bias;
            ++consistent;
        } else if (dl < 0.0f && dr < 0.0f) {
            s -= (-dl) + (-dr);
        } else {
            s += 0.25f * (dl + dr);
        }
    }

    for (int i = 1; i < len; ++i) {
        if ((l[i] > l[i - 1] && r[i] <= r[i - 1]) ||
            (r[i] > r[i - 1] && l[i] <= l[i - 1])) {
            s -= 0.5f;
        }
    }

    *score = s;
    return consistent;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_dual_stride_trend(const float *l, const float *r, int len, int stride, float bias, float *score)
{
    if (l == 0 || r == 0 || score == 0 || len <= 1 || stride <= 0 || stride >= len) {
        return 0;
    }

    int n = len - stride;
    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vint32m1_t vcons = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);

    for (int k = 0; k < n; k += (int)vl) {
        unsigned int rem = (unsigned int)(n - k);
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vl);

        vfloat32m1_t l_cur = __riscv_vle32_v_f32m1_m(m_active, l + stride + k, vl);
        vfloat32m1_t l_prev = __riscv_vle32_v_f32m1_m(m_active, l + k, vl);
        vfloat32m1_t r_cur = __riscv_vle32_v_f32m1_m(m_active, r + stride + k, vl);
        vfloat32m1_t r_prev = __riscv_vle32_v_f32m1_m(m_active, r + k, vl);

        vfloat32m1_t dl = __riscv_vfsub_vv_f32m1(l_cur, l_prev, vl);
        vfloat32m1_t dr = __riscv_vfsub_vv_f32m1(r_cur, r_prev, vl);
        vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(dl, dr, vl);

        vbool32_t dl_pos = __riscv_vmfgt_vf_f32m1_b32(dl, 0.0f, vl);
        vbool32_t dr_pos = __riscv_vmfgt_vf_f32m1_b32(dr, 0.0f, vl);
        vbool32_t dl_neg = __riscv_vmflt_vf_f32m1_b32(dl, 0.0f, vl);
        vbool32_t dr_neg = __riscv_vmflt_vf_f32m1_b32(dr, 0.0f, vl);

        vbool32_t m_pos = __riscv_vmand_mm_b32(m_active, __riscv_vmand_mm_b32(dl_pos, dr_pos, vl), vl);
        vbool32_t m_neg = __riscv_vmand_mm_b32(m_active, __riscv_vmand_mm_b32(dl_neg, dr_neg, vl), vl);
        vbool32_t m_any = __riscv_vmor_mm_b32(m_pos, m_neg, vl);
        vbool32_t m_else = __riscv_vmand_mm_b32(m_active, __riscv_vmnot_m_b32(m_any, vl), vl);

        vfloat32m1_t contrib_pos = __riscv_vfadd_vf_f32m1(sum, bias, vl);
        vfloat32m1_t contrib_else = __riscv_vfmul_vf_f32m1(sum, 0.25f, vl);

        vacc = __riscv_vfadd_vv_f32m1_m(m_pos, vacc, contrib_pos, vl);
        vacc = __riscv_vfadd_vv_f32m1_m(m_neg, vacc, sum, vl);
        vacc = __riscv_vfadd_vv_f32m1_m(m_else, vacc, contrib_else, vl);

        vcons = __riscv_vadd_vv_i32m1_m(m_pos, vcons, vone, vl);
    }

    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vs = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero_f, vl);
    float s = __riscv_vfmv_f_s_f32m1_f32(vs);

    vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vcons_sum = __riscv_vredsum_vs_i32m1_i32m1(vcons, vzero_i, vl);
    int consistent = __riscv_vmv_x_s_i32m1_i32(vcons_sum);

    int m = len - 1;
    if (m > 0) {
        size_t vlp = __riscv_vsetvl_e32m1((size_t)m);
        vuint32m1_t vidp = __riscv_vid_v_u32m1(vlp);
        vint32m1_t vpen = __riscv_vmv_v_x_i32m1(0, vlp);
        vint32m1_t vonep = __riscv_vmv_v_x_i32m1(1, vlp);

        for (int i = 1; i < len; i += (int)vlp) {
            unsigned int rem = (unsigned int)(len - i);
            vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vidp, rem, vlp);

            vfloat32m1_t l_cur = __riscv_vle32_v_f32m1_m(m_active, l + i, vlp);
            vfloat32m1_t l_prev = __riscv_vle32_v_f32m1_m(m_active, l + i - 1, vlp);
            vfloat32m1_t r_cur = __riscv_vle32_v_f32m1_m(m_active, r + i, vlp);
            vfloat32m1_t r_prev = __riscv_vle32_v_f32m1_m(m_active, r + i - 1, vlp);

            vbool32_t l_up = __riscv_vmfgt_vv_f32m1_b32(l_cur, l_prev, vlp);
            vbool32_t r_up = __riscv_vmfgt_vv_f32m1_b32(r_cur, r_prev, vlp);
            vbool32_t l_le = __riscv_vmfle_vv_f32m1_b32(l_cur, l_prev, vlp);
            vbool32_t r_le = __riscv_vmfle_vv_f32m1_b32(r_cur, r_prev, vlp);

            vbool32_t a = __riscv_vmand_mm_b32(l_up, r_le, vlp);
            vbool32_t b = __riscv_vmand_mm_b32(r_up, l_le, vlp);
            vbool32_t cond = __riscv_vmand_mm_b32(m_active, __riscv_vmor_mm_b32(a, b, vlp), vlp);

            vpen = __riscv_vadd_vv_i32m1_m(cond, vpen, vonep, vlp);
        }

        vint32m1_t vpen_sum = __riscv_vredsum_vs_i32m1_i32m1(vpen, __riscv_vmv_v_x_i32m1(0, vlp), vlp);
        int penalties = __riscv_vmv_x_s_i32m1_i32(vpen_sum);
        s -= 0.5f * (float)penalties;
    }

    *score = s;
    return consistent;
}
