/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1241
 * Dataset record id: teacher::codenet_2c212217cf8a52ae_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c212217cf8a52ae_simple_seed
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
int convert(const char *s) {
    int i = 0;
    int ret = 0;
    while (s[i] != '\0') {
        int n = s[i] - '0';
        int is_digit = (unsigned)n <= 9u;
        char u = s[i + is_digit];
        int unit = (u == 'm') * 1000 + (u == 'c') * 100 + (u == 'x') * 10 + (u == 'i');
        ret += (is_digit ? n : 1) * unit;
        i += unit ? (1 + is_digit) : 1;
    }
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int convert(const char *s)
{
    int ret = 0;

    int len = 0;
    while (s[len] != '\0') {
        ++len;
    }
    if (len == 0) {
        return 0;
    }

    {
        unsigned char ch = (unsigned char)s[0];
        int n = (int)ch - (int)'0';
        int is_digit = (unsigned)n <= 9u;
        unsigned char u = (unsigned char)s[0 + is_digit];
        int unit = (u == (unsigned char)'m') * 1000 + (u == (unsigned char)'c') * 100 +
                   (u == (unsigned char)'x') * 10 + (u == (unsigned char)'i');
        ret += (is_digit ? n : 1) * unit;
    }

    if (len > 1) {
        int i = 1;
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)(len - i));
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0u, vlmax);

        while (i < len) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(len - i));
            vuint8m1_t vprev = __riscv_vle8_v_u8m1((const uint8_t *)(s + i - 1), vl);
            vuint8m1_t vcur = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);
            vuint8m1_t vnext = __riscv_vle8_v_u8m1((const uint8_t *)(s + i + 1), vl);

            vuint8m1_t cur_d = __riscv_vsub_vx_u8m1(vcur, (uint8_t)'0', vl);
            vuint8m1_t prev_d = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
            vbool8_t cur_is_digit = __riscv_vmsleu_vx_u8m1_b8(cur_d, (uint8_t)9, vl);
            vbool8_t prev_is_digit = __riscv_vmsleu_vx_u8m1_b8(prev_d, (uint8_t)9, vl);

            vbool8_t nm = __riscv_vmseq_vx_u8m1_b8(vnext, (uint8_t)'m', vl);
            vbool8_t nc = __riscv_vmseq_vx_u8m1_b8(vnext, (uint8_t)'c', vl);
            vbool8_t nx = __riscv_vmseq_vx_u8m1_b8(vnext, (uint8_t)'x', vl);
            vbool8_t ni = __riscv_vmseq_vx_u8m1_b8(vnext, (uint8_t)'i', vl);
            vbool8_t next_is_unit = __riscv_vmor_mm_b8(nm, nc, vl);
            next_is_unit = __riscv_vmor_mm_b8(next_is_unit, nx, vl);
            next_is_unit = __riscv_vmor_mm_b8(next_is_unit, ni, vl);

            vbool8_t cm = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'m', vl);
            vbool8_t cc = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'c', vl);
            vbool8_t cx = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'x', vl);
            vbool8_t ci = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'i', vl);
            vbool8_t cur_is_unit = __riscv_vmor_mm_b8(cm, cc, vl);
            cur_is_unit = __riscv_vmor_mm_b8(cur_is_unit, cx, vl);
            cur_is_unit = __riscv_vmor_mm_b8(cur_is_unit, ci, vl);

            vbool8_t digitpair = __riscv_vmand_mm_b8(cur_is_digit, next_is_unit, vl);
            vbool8_t unitalone = __riscv_vmandn_mm_b8(cur_is_unit, prev_is_digit, vl);

            size_t vl32 = __riscv_vsetvl_e32m4(vl);
            vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0u, vl32);

            vuint32m4_t unit_next = __riscv_vmv_v_x_u32m4(0u, vl32);
            unit_next = __riscv_vmerge_vxm_u32m4(unit_next, 1000u, nm, vl32);
            unit_next = __riscv_vmerge_vxm_u32m4(unit_next, 100u, nc, vl32);
            unit_next = __riscv_vmerge_vxm_u32m4(unit_next, 10u, nx, vl32);
            unit_next = __riscv_vmerge_vxm_u32m4(unit_next, 1u, ni, vl32);

            vuint32m4_t unit_cur = __riscv_vmv_v_x_u32m4(0u, vl32);
            unit_cur = __riscv_vmerge_vxm_u32m4(unit_cur, 1000u, cm, vl32);
            unit_cur = __riscv_vmerge_vxm_u32m4(unit_cur, 100u, cc, vl32);
            unit_cur = __riscv_vmerge_vxm_u32m4(unit_cur, 10u, cx, vl32);
            unit_cur = __riscv_vmerge_vxm_u32m4(unit_cur, 1u, ci, vl32);

            vuint32m4_t digit_val = __riscv_vzext_vf4_u32m4(cur_d, vl32);

            vuint32m4_t prod = __riscv_vmul_vv_u32m4(digit_val, unit_next, vl32);
            vuint32m4_t digit_contrib = __riscv_vmerge_vvm_u32m4(vzero, prod, digitpair, vl32);
            vuint32m4_t unit_contrib = __riscv_vmerge_vvm_u32m4(vzero, unit_cur, unitalone, vl32);
            vuint32m4_t contrib = __riscv_vadd_vv_u32m4(digit_contrib, unit_contrib, vl32);
            vacc = __riscv_vadd_vv_u32m4(vacc, contrib, vl32);

            i += (int)vl;
        }

        size_t vl32 = __riscv_vsetvl_e32m4(vlmax);
        vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, vl32);
        vuint32m1_t vsum = __riscv_vredsum_vs_u32m4_u32m1(vacc, vinit, vl32);
        ret += (int)__riscv_vmv_x_s_u32m1_u32(vsum);
    }

    return ret;
}
