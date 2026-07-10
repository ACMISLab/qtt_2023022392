/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4716
 * Dataset record id: teacher::codenet_b70b495e0e323e80_simple_seed::grounded_direct_v1
 * sample_id: codenet_b70b495e0e323e80_simple_seed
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
int compute_simple_score(const char *s, const char ch[4], const int d[4]) {
    int num = 1, ans = 0;
    while (*s) {
        for (int i = 0; i < 4; ++i) {
            if (*s == ch[i]) {
                ans += d[i] * num;
            }
        }
        if (*s >= '0' && *s <= '9') {
            num = *s - '0';
        }
        ++s;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_simple_score(const char *s, const char ch[4], const int d[4])
{
    int num = 1;
    int ans_scalar = 0;

    size_t len = 0;
    while (s[len]) {
        ++len;
    }
    if (len == 0) {
        return 0;
    }

    const unsigned char *p = (const unsigned char *)s;

    const unsigned char c0 = (unsigned char)ch[0];
    const unsigned char c1 = (unsigned char)ch[1];
    const unsigned char c2 = (unsigned char)ch[2];
    const unsigned char c3 = (unsigned char)ch[3];

    const int d0 = d[0];
    const int d1 = d[1];
    const int d2 = d[2];
    const int d3 = d[3];

    const size_t vlmax = __riscv_vsetvl_e8m1(len);
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);
    vint32m4_t vacc = vzero32;

    size_t idx = 0;
    while (idx < len) {
        size_t rem = len - idx;
        uint32_t rem32 = (rem > (size_t)0xffffffffu) ? 0xffffffffu : (uint32_t)rem;
        vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, rem32, vlmax);

        vuint8m1_t vc = __riscv_vle8_v_u8m1_m(m_act, p + idx, vlmax);

        vuint8m1_t vdig = __riscv_vsub_vx_u8m1(vc, (unsigned char)'0', vlmax);
        vbool8_t m_dig = __riscv_vmsleu_vx_u8m1_b8(vdig, (unsigned char)9, vlmax);
        m_dig = __riscv_vmand_mm_b8(m_act, m_dig, vlmax);

        long first = __riscv_vfirst_m_b8(m_dig, vlmax);

        vbool8_t m_use = m_act;
        if (first >= 0) {
            m_use = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)first, vlmax);
            m_use = __riscv_vmand_mm_b8(m_use, m_act, vlmax);
        }

        const int k0 = d0 * num;
        const int k1 = d1 * num;
        const int k2 = d2 * num;
        const int k3 = d3 * num;

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vc, c0, vlmax);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, c1, vlmax);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vc, c2, vlmax);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vc, c3, vlmax);

        m0 = __riscv_vmand_mm_b8(m_use, m0, vlmax);
        m1 = __riscv_vmand_mm_b8(m_use, m1, vlmax);
        m2 = __riscv_vmand_mm_b8(m_use, m2, vlmax);
        m3 = __riscv_vmand_mm_b8(m_use, m3, vlmax);

        vint32m4_t vchunk = vzero32;
        vchunk = __riscv_vadd_vv_i32m4(vchunk, __riscv_vmerge_vxm_i32m4(vzero32, k0, m0, vlmax), vlmax);
        vchunk = __riscv_vadd_vv_i32m4(vchunk, __riscv_vmerge_vxm_i32m4(vzero32, k1, m1, vlmax), vlmax);
        vchunk = __riscv_vadd_vv_i32m4(vchunk, __riscv_vmerge_vxm_i32m4(vzero32, k2, m2, vlmax), vlmax);
        vchunk = __riscv_vadd_vv_i32m4(vchunk, __riscv_vmerge_vxm_i32m4(vzero32, k3, m3, vlmax), vlmax);
        vacc = __riscv_vadd_vv_i32m4(vacc, vchunk, vlmax);

        if (first >= 0) {
            unsigned char c = p[idx + (size_t)first];
            if (c == c0) ans_scalar += d0 * num;
            if (c == c1) ans_scalar += d1 * num;
            if (c == c2) ans_scalar += d2 * num;
            if (c == c3) ans_scalar += d3 * num;
            num = (int)(c - (unsigned char)'0');
            idx += (size_t)first + 1;
        } else {
            size_t chunk = len - idx;
            if (chunk > vlmax) {
                chunk = vlmax;
            }
            idx += chunk;
        }
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
    return ans_scalar + __riscv_vmv_x_s_i32m1_i32(vred);
}
