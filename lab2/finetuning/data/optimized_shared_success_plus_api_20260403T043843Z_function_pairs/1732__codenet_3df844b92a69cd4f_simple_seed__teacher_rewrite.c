/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1732
 * Dataset record id: teacher::codenet_3df844b92a69cd4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_3df844b92a69cd4f_simple_seed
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
int mcxitoi(const char *s) {
    int sum = 0;
    int st = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        char ch = s[i];
        if (ch >= '0' && ch <= '9') {
            st = ch - '0';
        } else {
            int value = 0;
            switch (ch) {
                case 'm': value = 1000; break;
                case 'c': value = 100; break;
                case 'x': value = 10; break;
                case 'i': value = 1; break;
                default: break;
            }
            sum += value * st;
            st = value ? 1 : st;
        }
    }
    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxitoi(const char *s)
{
    int len = 0;
    for (;;) {
        unsigned char uc = (unsigned char)s[len];
        if (uc == 0) {
            break;
        }
        char ch = (char)uc;
        if ((ch >= '0' && ch <= '9') || ch == 'm' || ch == 'c' || ch == 'x' || ch == 'i') {
            ++len;
            continue;
        }

        int sum = 0;
        int st = 1;
        for (int i = 0; s[i] != '\0'; ++i) {
            char c = s[i];
            if (c >= '0' && c <= '9') {
                st = c - '0';
            } else {
                int value = 0;
                switch (c) {
                    case 'm': value = 1000; break;
                    case 'c': value = 100; break;
                    case 'x': value = 10; break;
                    case 'i': value = 1; break;
                    default: break;
                }
                sum += value * st;
                st = value ? 1 : st;
            }
        }
        return sum;
    }

    if (len <= 0) {
        return 0;
    }

    size_t vl = __riscv_vsetvl_e32m4((size_t)len);
    if (vl < 2) {
        int sum = 0;
        int st = 1;
        for (int i = 0; i < len; ++i) {
            char c = s[i];
            if (c >= '0' && c <= '9') {
                st = c - '0';
            } else {
                int value = 0;
                switch (c) {
                    case 'm': value = 1000; break;
                    case 'c': value = 100; break;
                    case 'x': value = 10; break;
                    case 'i': value = 1; break;
                    default: break;
                }
                sum += value * st;
                st = value ? 1 : st;
            }
        }
        return sum;
    }

    const uint8_t *p = (const uint8_t *)s;
    const int vl_i = (int)vl;
    const int full_len = (len / vl_i) * vl_i;

    vuint32m4_t vzero32 = __riscv_vmv_v_x_u32m4(0u, vl);
    vuint32m4_t vone32 = __riscv_vmv_v_x_u32m4(1u, vl);
    vuint32m4_t vacc = vzero32;
    vuint8m1_t vid8 = __riscv_vid_v_u8m1(vl);

    uint8_t prev_scalar = 0;
    for (int i = 0; i < full_len; i += vl_i) {
        vuint8m1_t vch = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t vprev = __riscv_vslide1down_vx_u8m1(vch, prev_scalar, vl);

        vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'m', vl);
        vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'c', vl);
        vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'x', vl);
        vbool8_t mi = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'i', vl);

        vuint32m4_t vval = vzero32;
        vval = __riscv_vmerge_vxm_u32m4(vval, 1000u, mm, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 100u, mc, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 10u, mx, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 1u, mi, vl);

        vuint8m1_t vpdig8 = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
        vbool8_t mpd = __riscv_vmsleu_vx_u8m1_b8(vpdig8, (uint8_t)('9' - '0'), vl);
        vuint32m4_t vpdig32 = __riscv_vzext_vf4_u32m4(vpdig8, vl);
        vuint32m4_t vmult = __riscv_vmerge_vvm_u32m4(vone32, vpdig32, mpd, vl);

        vuint32m4_t vprod = __riscv_vmul_vv_u32m4(vval, vmult, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, vprod, vl);

        prev_scalar = p[i + vl_i - 1];
    }

    if (full_len < len) {
        int remaining = len - full_len;
        int tail_start = len - vl_i;
        vuint8m1_t vch = __riscv_vle8_v_u8m1(p + tail_start, vl);
        uint8_t prev0 = (tail_start > 0) ? p[tail_start - 1] : (uint8_t)0;
        vuint8m1_t vprev = __riscv_vslide1down_vx_u8m1(vch, prev0, vl);

        vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'m', vl);
        vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'c', vl);
        vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'x', vl);
        vbool8_t mi = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'i', vl);

        vuint32m4_t vval = vzero32;
        vval = __riscv_vmerge_vxm_u32m4(vval, 1000u, mm, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 100u, mc, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 10u, mx, vl);
        vval = __riscv_vmerge_vxm_u32m4(vval, 1u, mi, vl);

        vuint8m1_t vpdig8 = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
        vbool8_t mpd = __riscv_vmsleu_vx_u8m1_b8(vpdig8, (uint8_t)('9' - '0'), vl);
        vuint32m4_t vpdig32 = __riscv_vzext_vf4_u32m4(vpdig8, vl);
        vuint32m4_t vmult = __riscv_vmerge_vvm_u32m4(vone32, vpdig32, mpd, vl);

        vuint32m4_t vprod = __riscv_vmul_vv_u32m4(vval, vmult, vl);

        int offset = vl_i - remaining;
        vbool8_t mskip = __riscv_vmsleu_vx_u8m1_b8(vid8, (uint8_t)(offset - 1), vl);
        vprod = __riscv_vmerge_vxm_u32m4(vprod, 0u, mskip, vl);
        vacc = __riscv_vadd_vv_u32m4(vacc, vprod, vl);
    }

    vuint32m1_t vinit = __riscv_vmv_v_x_u32m1(0u, 1);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vacc, vinit, vl);
    return (int)__riscv_vmv_x_s_u32m1_u32(vred);
}
