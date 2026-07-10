/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4328
 * Dataset record id: teacher::codenet_a59d337302ad9d0a_simple_seed::grounded_direct_v1
 * sample_id: codenet_a59d337302ad9d0a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int check(const char *str, int n) {
    int paren = 0;
    int bracket = 0;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        char c = str[i];
        int is_lp = (c == '(');
        int is_rp = (c == ')');
        int is_lb = (c == '[');
        int is_rb = (c == ']');
        paren += is_lp - is_rp;
        bracket += is_lb - is_rb;
        bad += (paren < 0) | (bracket < 0);
    }
    bad += (paren != 0) | (bracket != 0);
    return bad == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check(const char *str, int n)
{
    if (n <= 0) {
        return 1;
    }

    int paren = 0;
    int bracket = 0;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t vc = __riscv_vle8_v_u8m1((const uint8_t *)(str + i), vl);

        vbool8_t m_lp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vl);
        vbool8_t m_rp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vl);
        vbool8_t m_lb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vl);
        vbool8_t m_rb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vl);

        vint32m4_t zero = __riscv_vmv_v_x_i32m4(0, vl);

        vint32m4_t v_lp = __riscv_vmerge_vxm_i32m4(zero, 1, m_lp, vl);
        vint32m4_t v_rp = __riscv_vmerge_vxm_i32m4(zero, 1, m_rp, vl);
        vint32m4_t v_lb = __riscv_vmerge_vxm_i32m4(zero, 1, m_lb, vl);
        vint32m4_t v_rb = __riscv_vmerge_vxm_i32m4(zero, 1, m_rb, vl);

        vint32m4_t pref_p = __riscv_vsub_vv_i32m4(v_lp, v_rp, vl);
        vint32m4_t pref_b = __riscv_vsub_vv_i32m4(v_lb, v_rb, vl);

        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m4_t sh_p = __riscv_vslideup_vx_i32m4(zero, pref_p, off, vl);
            vint32m4_t sh_b = __riscv_vslideup_vx_i32m4(zero, pref_b, off, vl);
            pref_p = __riscv_vadd_vv_i32m4(pref_p, sh_p, vl);
            pref_b = __riscv_vadd_vv_i32m4(pref_b, sh_b, vl);
        }

        vint32m4_t v_paren = __riscv_vmv_v_x_i32m4(paren, vl);
        vint32m4_t v_bracket = __riscv_vmv_v_x_i32m4(bracket, vl);
        vint32m4_t cnt_p = __riscv_vadd_vv_i32m4(pref_p, v_paren, vl);
        vint32m4_t cnt_b = __riscv_vadd_vv_i32m4(pref_b, v_bracket, vl);

        vbool8_t m_neg_p = __riscv_vmslt_vx_i32m4_b8(cnt_p, 0, vl);
        vbool8_t m_neg_b = __riscv_vmslt_vx_i32m4_b8(cnt_b, 0, vl);
        vbool8_t m_neg = __riscv_vmor_mm_b8(m_neg_p, m_neg_b, vl);
        long first_neg = __riscv_vfirst_m_b8(m_neg, vl);
        if (first_neg >= 0) {
            return 0;
        }

        size_t last = vl - 1;
        vint32m4_t last_p = __riscv_vslidedown_vx_i32m4(pref_p, last, vl);
        vint32m4_t last_b = __riscv_vslidedown_vx_i32m4(pref_b, last, vl);
        paren += __riscv_vmv_x_s_i32m4_i32(last_p);
        bracket += __riscv_vmv_x_s_i32m4_i32(last_b);

        i += (int)vl;
    }

    return (paren == 0) & (bracket == 0);
}
