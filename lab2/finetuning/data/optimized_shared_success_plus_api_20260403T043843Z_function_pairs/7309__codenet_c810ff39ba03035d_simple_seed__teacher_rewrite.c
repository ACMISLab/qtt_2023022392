/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7309
 * Dataset record id: teacher::codenet_c810ff39ba03035d_simple_seed::grounded_direct_v1
 * sample_id: codenet_c810ff39ba03035d_simple_seed
 * split: test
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
float codenet_simple_seed_fp_v1_simple_seed(const float *restrict input, int start, int end) {
    float area = 0.0f;
    int height = 0;

    for (int i = start; i < end; ++i) {
        int c = (int)input[i];
        int m_slash = (c == 47);
        int m_bslash = (c == 92);
        int m_us = (c == 95);

        float h = (float)height;
        area += (float)m_slash * (-(h + 0.5f))
              + (float)m_bslash * (-(h - 0.5f))
              + (float)m_us * (-h);

        height += m_slash - m_bslash;
    }

    return area;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float codenet_simple_seed_fp_v1_simple_seed(const float *restrict input, int start, int end) {
    int height = 0;

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = start;
    while (i < end) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(end - i));

        vfloat32m1_t vin = __riscv_vle32_v_f32m1(input + i, vl);
        vint32m1_t vc = __riscv_vfcvt_rtz_x_f_v_i32m1(vin, vl);

        vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);

        vbool32_t m_slash = __riscv_vmseq_vx_i32m1_b32(vc, 47, vl);
        vbool32_t m_bslash = __riscv_vmseq_vx_i32m1_b32(vc, 92, vl);
        vbool32_t m_us = __riscv_vmseq_vx_i32m1_b32(vc, 95, vl);

        vint32m1_t v_slash = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_slash, vl);
        vint32m1_t v_bslash = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_bslash, vl);
        vint32m1_t v_us = __riscv_vmerge_vxm_i32m1(vzero_i, 1, m_us, vl);

        vint32m1_t v_delta = __riscv_vsub_vv_i32m1(v_slash, v_bslash, vl);

        vint32m1_t v_ps = v_delta;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t v_shift = __riscv_vslideup_vx_i32m1(vzero_i, v_ps, off, vl);
            v_ps = __riscv_vadd_vv_i32m1(v_ps, v_shift, vl);
        }

        vint32m1_t v_excl = __riscv_vsub_vv_i32m1(v_ps, v_delta, vl);
        vint32m1_t v_h0 = __riscv_vmv_v_x_i32m1(height, vl);
        vint32m1_t v_h = __riscv_vadd_vv_i32m1(v_h0, v_excl, vl);

        vfloat32m1_t vf_h = __riscv_vfcvt_f_x_v_f32m1(v_h, vl);

        vint32m1_t v_total_i = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(v_slash, v_bslash, vl), v_us, vl);
        vfloat32m1_t vf_total = __riscv_vfcvt_f_x_v_f32m1(v_total_i, vl);

        vfloat32m1_t vf_prod = __riscv_vfmul_vv_f32m1(vf_h, vf_total, vl);
        vfloat32m1_t vf_term0 = __riscv_vfneg_v_f32m1(vf_prod, vl);

        vfloat32m1_t vf_slash = __riscv_vfcvt_f_x_v_f32m1(v_slash, vl);
        vfloat32m1_t vf_bslash = __riscv_vfcvt_f_x_v_f32m1(v_bslash, vl);

        vfloat32m1_t vf_bias = __riscv_vfmul_vf_f32m1(vf_slash, -0.5f, vl);
        vf_bias = __riscv_vfmacc_vf_f32m1(vf_bias, 0.5f, vf_bslash, vl);

        vfloat32m1_t vf_contrib = __riscv_vfadd_vv_f32m1(vf_term0, vf_bias, vl);
        vacc = __riscv_vfadd_vv_f32m1(vacc, vf_contrib, vl);

        vint32m1_t v_last = __riscv_vslidedown_vx_i32m1(v_ps, (long)(vl - 1), vl);
        height += __riscv_vmv_x_s_i32m1_i32(v_last);

        i += (int)vl;
    }

    vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t v_sum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero_f, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(v_sum);
}
