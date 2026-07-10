/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0800
 * Dataset record id: teacher::codenet_10fa83c98d21f5d6_simple_seed::grounded_direct_v1
 * sample_id: codenet_10fa83c98d21f5d6_simple_seed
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
void parse_mcxi_pair(const char *s, const char c[2], int mcxi[2]) {
    for (int i = 0; s[i] != '\0'; ++i) {
        char prev = (i == 0) ? '1' : s[i - 1];
        int add = (prev >= '0' && prev <= '9') ? (prev - '0') : 1;
        if (s[i] == c[0]) {
            mcxi[0] += add;
        } else if (s[i] == c[1]) {
            mcxi[1] += add;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void parse_mcxi_pair(const char *s, const char c[2], int mcxi[2])
{
    int acc0 = mcxi[0];
    int acc1 = mcxi[1];

    const unsigned char *p = (const unsigned char *)s;
    const unsigned char c0 = (unsigned char)c[0];
    const unsigned char c1 = (unsigned char)c[1];

    size_t n = 0;
    while (p[n] != 0)
        ++n;

    if (n == 0) {
        return;
    }

    const size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    vuint32m4_t vacc0 = __riscv_vmv_v_x_u32m4(0, vlmax);
    vuint32m4_t vacc1 = __riscv_vmv_v_x_u32m4(0, vlmax);

    unsigned char prev = (unsigned char)'1';

    for (size_t idx = 0; idx < n; idx += vlmax) {
        size_t rem = n - idx;
        if (rem > (size_t)0xffffffffu) {
            rem = (size_t)0xffffffffu;
        }

        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
        vuint8m1_t vc = __riscv_vle8_v_u8m1_m(m_act, p + idx, vlmax);
        vc = __riscv_vmerge_vxm_u8m1(vc, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

        vuint8m1_t vp = __riscv_vslide1up_vx_u8m1(vc, prev, vlmax);

        size_t chunk = n - idx;
        if (chunk > vlmax) {
            chunk = vlmax;
        }
        prev = p[idx + chunk - 1];

        vbool8_t mdig_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vp, (unsigned char)'0', vlmax);
        vbool8_t mdig_le9 = __riscv_vmsleu_vx_u8m1_b8(vp, (unsigned char)'9', vlmax);
        vbool8_t mdig = __riscv_vmand_mm_b8(mdig_ge0, mdig_le9, vlmax);

        vuint8m1_t vp_m0 = __riscv_vsub_vx_u8m1(vp, (unsigned char)'0', vlmax);
        vuint8m1_t vadd_u8 =
            __riscv_vmerge_vxm_u8m1(vp_m0, 1, __riscv_vmnot_m_b8(mdig, vlmax), vlmax);
        vuint32m4_t vadd = __riscv_vzext_vf4_u32m4(vadd_u8, vlmax);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vc, c0, vlmax);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, c1, vlmax);
        m0 = __riscv_vmand_mm_b8(m0, m_act, vlmax);
        m1 = __riscv_vmand_mm_b8(m1, m_act, vlmax);
        m1 = __riscv_vmand_mm_b8(m1, __riscv_vmnot_m_b8(m0, vlmax), vlmax);

        vuint32m4_t v0 = __riscv_vmerge_vxm_u32m4(vadd, 0, __riscv_vmnot_m_b8(m0, vlmax), vlmax);
        vuint32m4_t v1 = __riscv_vmerge_vxm_u32m4(vadd, 0, __riscv_vmnot_m_b8(m1, vlmax), vlmax);
        vacc0 = __riscv_vadd_vv_u32m4(vacc0, v0, vlmax);
        vacc1 = __riscv_vadd_vv_u32m4(vacc1, v1, vlmax);
    }

    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t r0 = __riscv_vredsum_vs_u32m4_u32m1(vacc0, z, vlmax);
    vuint32m1_t r1 = __riscv_vredsum_vs_u32m4_u32m1(vacc1, z, vlmax);

    uint32_t t0 = 0;
    uint32_t t1 = 0;
    __riscv_vse32_v_u32m1(&t0, r0, 1);
    __riscv_vse32_v_u32m1(&t1, r1, 1);

    mcxi[0] = acc0 + (int)t0;
    mcxi[1] = acc1 + (int)t1;
}
