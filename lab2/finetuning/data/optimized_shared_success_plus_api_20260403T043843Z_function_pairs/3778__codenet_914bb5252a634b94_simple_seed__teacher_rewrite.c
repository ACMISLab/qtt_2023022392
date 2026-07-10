/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3778
 * Dataset record id: teacher::codenet_914bb5252a634b94_simple_seed::grounded_direct_v1
 * sample_id: codenet_914bb5252a634b94_simple_seed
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
int add_mcxi(const char *a, const char *b) {
    int ina = 0, inb = 0;
    for (int p = 0; p < 2; ++p) {
        const char *s = (p == 0) ? a : b;
        int *out = (p == 0) ? &ina : &inb;
        int status = 1;
        for (int i = 0; s[i] != '\0'; ++i) {
            char ch = s[i];
            int digit = (ch >= '0' && ch <= '9') ? (ch - '0') : -1;
            if (digit >= 0) {
                status = digit;
            } else {
                int kake = (ch == 'm') ? 1000 : (ch == 'c') ? 100 : (ch == 'x') ? 10 : 1;
                *out += status * kake;
                status = 1;
            }
        }
    }
    return ina + inb;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int add_mcxi(const char *a, const char *b)
{
    int out_a = 0;
    int out_b = 0;

    for (int pass = 0; pass < 2; ++pass) {
        const unsigned char *s = (const unsigned char *)((pass == 0) ? a : b);

        size_t n = 0;
        while (s[n] != 0) {
            ++n;
        }

        if (n == 0) {
            if (pass == 0) {
                out_a = 0;
            } else {
                out_b = 0;
            }
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e8m1(n);
        vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
        vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

        unsigned char prev = (unsigned char)'1';

        for (size_t idx = 0; idx < n; idx += vlmax) {
            size_t rem = n - idx;
            if (rem > (size_t)0xffffffffu) {
                rem = (size_t)0xffffffffu;
            }

            vbool8_t m_act = __riscv_vmsltu_vx_u32m4_b8(vid, (uint32_t)rem, vlmax);
            vuint8m1_t vc = __riscv_vle8_v_u8m1_m(m_act, s + idx, vlmax);
            vc = __riscv_vmerge_vxm_u8m1(vc, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

            vuint8m1_t vp = __riscv_vslide1up_vx_u8m1(vc, prev, vlmax);

            size_t chunk = n - idx;
            if (chunk > vlmax) {
                chunk = vlmax;
            }
            prev = s[idx + chunk - 1];

            vbool8_t mdig_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vp, (unsigned char)'0', vlmax);
            vbool8_t mdig_le9 = __riscv_vmsleu_vx_u8m1_b8(vp, (unsigned char)'9', vlmax);
            vbool8_t mdig = __riscv_vmand_mm_b8(mdig_ge0, mdig_le9, vlmax);
            vuint8m1_t vp_m0 = __riscv_vsub_vx_u8m1(vp, (unsigned char)'0', vlmax);
            vuint8m1_t vmult_u8 =
                __riscv_vmerge_vxm_u8m1(vp_m0, 1, __riscv_vmnot_m_b8(mdig, vlmax), vlmax);
            vuint32m4_t vmult = __riscv_vzext_vf4_u32m4(vmult_u8, vlmax);

            vbool8_t c_dig_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vc, (unsigned char)'0', vlmax);
            vbool8_t c_dig_le9 = __riscv_vmsleu_vx_u8m1_b8(vc, (unsigned char)'9', vlmax);
            vbool8_t c_is_digit = __riscv_vmand_mm_b8(c_dig_ge0, c_dig_le9, vlmax);

            vbool8_t m_m = __riscv_vmseq_vx_u8m1_b8(vc, (unsigned char)'m', vlmax);
            vbool8_t m_c = __riscv_vmseq_vx_u8m1_b8(vc, (unsigned char)'c', vlmax);
            vbool8_t m_x = __riscv_vmseq_vx_u8m1_b8(vc, (unsigned char)'x', vlmax);

            vuint32m4_t vbase = __riscv_vmv_v_x_u32m4(1, vlmax);
            vbase = __riscv_vmerge_vxm_u32m4(vbase, 10, m_x, vlmax);
            vbase = __riscv_vmerge_vxm_u32m4(vbase, 100, m_c, vlmax);
            vbase = __riscv_vmerge_vxm_u32m4(vbase, 1000, m_m, vlmax);

            vbase = __riscv_vmerge_vxm_u32m4(vbase, 0, c_is_digit, vlmax);
            vbase = __riscv_vmerge_vxm_u32m4(vbase, 0, __riscv_vmnot_m_b8(m_act, vlmax), vlmax);

            vuint32m4_t vcontrib = __riscv_vmul_vv_u32m4(vbase, vmult, vlmax);
            vacc = __riscv_vadd_vv_u32m4(vacc, vcontrib, vlmax);
        }

        vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0, 1);
        vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, vz, vlmax);

        uint32_t total = 0;
        __riscv_vse32_v_u32m1(&total, red, 1);

        if (pass == 0) {
            out_a = (int)total;
        } else {
            out_b = (int)total;
        }
    }

    return out_a + out_b;
}
