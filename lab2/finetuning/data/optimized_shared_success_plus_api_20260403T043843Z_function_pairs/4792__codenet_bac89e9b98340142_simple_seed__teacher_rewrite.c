/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4792
 * Dataset record id: teacher::codenet_bac89e9b98340142_simple_seed::grounded_direct_v1
 * sample_id: codenet_bac89e9b98340142_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int weighted_alpha_sum(const char *s, const int *num) {
    int n = 0;
    for (int i = 0; s[i] != '\0'; ++i) {
        unsigned char c = (unsigned char)s[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            int p = 1;
            if (i > 0) {
                unsigned char prev = (unsigned char)s[i - 1];
                if (prev >= '0' && prev <= '9') {
                    p = prev - '0';
                }
            }
            n += p * num[c];
        }
    }
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_alpha_sum(const char *s, const int *num)
{
    const size_t vlmax = __riscv_vsetvl_e8mf4((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    size_t i = 0;
    uint8_t prev_char = 0;

    for (;;) {
        vuint8mf4_t vc = __riscv_vle8_v_u8mf4((const uint8_t *)s + i, vlmax);
        vbool32_t m_zero = __riscv_vmseq_vx_u8mf4_b32(vc, (uint8_t)0, vlmax);
        long first = __riscv_vfirst_m_b32(m_zero, vlmax);

        size_t active = (first < 0) ? vlmax : (size_t)first;
        if (active == 0) {
            break;
        }

        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)active, vlmax);
        vuint8mf4_t vprev = __riscv_vslide1up_vx_u8mf4(vc, prev_char, vlmax);

        vbool32_t m_ge_a = __riscv_vmsgeu_vx_u8mf4_b32(vc, (uint8_t)'a', vlmax);
        vbool32_t m_le_z = __riscv_vmsleu_vx_u8mf4_b32(vc, (uint8_t)'z', vlmax);
        vbool32_t m_lower = __riscv_vmand_mm_b32(m_ge_a, m_le_z, vlmax);
        vbool32_t m_ge_A = __riscv_vmsgeu_vx_u8mf4_b32(vc, (uint8_t)'A', vlmax);
        vbool32_t m_le_Z = __riscv_vmsleu_vx_u8mf4_b32(vc, (uint8_t)'Z', vlmax);
        vbool32_t m_upper = __riscv_vmand_mm_b32(m_ge_A, m_le_Z, vlmax);
        vbool32_t m_alpha = __riscv_vmor_mm_b32(m_lower, m_upper, vlmax);

        vbool32_t m_prev_ge_0 = __riscv_vmsgeu_vx_u8mf4_b32(vprev, (uint8_t)'0', vlmax);
        vbool32_t m_prev_le_9 = __riscv_vmsleu_vx_u8mf4_b32(vprev, (uint8_t)'9', vlmax);
        vbool32_t m_digit = __riscv_vmand_mm_b32(m_prev_ge_0, m_prev_le_9, vlmax);

        vuint16mf2_t c16 = __riscv_vwaddu_vx_u16mf2(vc, (uint8_t)0, vlmax);
        vuint32m1_t c32 = __riscv_vwaddu_vx_u32m1(c16, (uint16_t)0, vlmax);
        vuint32m1_t offs = __riscv_vsll_vx_u32m1(c32, 2, vlmax);
        vint32m1_t vnum = __riscv_vluxei32_v_i32m1(num, offs, vlmax);

        vuint16mf2_t p16 = __riscv_vwaddu_vx_u16mf2(vprev, (uint8_t)0, vlmax);
        vuint32m1_t p32 = __riscv_vwaddu_vx_u32m1(p16, (uint16_t)0, vlmax);
        vuint32m1_t digit = __riscv_vsub_vx_u32m1(p32, (uint32_t)'0', vlmax);

        vbool32_t m_not_digit = __riscv_vmnot_m_b32(m_digit, vlmax);
        vuint32m1_t p_fac_u32 = __riscv_vmerge_vxm_u32m1(digit, 1u, m_not_digit, vlmax);
        vint32m1_t p_fac = __riscv_vreinterpret_v_u32m1_i32m1(p_fac_u32);

        vint32m1_t contrib = __riscv_vmul_vv_i32m1(vnum, p_fac, vlmax);
        vbool32_t m_add = __riscv_vmand_mm_b32(m_active, m_alpha, vlmax);
        vacc = __riscv_vadd_vv_i32m1_m(m_add, vacc, contrib, vlmax);

        prev_char = (uint8_t)s[i + active - 1];
        i += active;
        if (first >= 0) {
            break;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, vred, (size_t)1);
    return (int)tmp[0];
}
