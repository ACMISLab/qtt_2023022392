/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5515
 * Dataset record id: teacher::codenet_db19349c1927ed60_simple_seed::grounded_direct_v1
 * sample_id: codenet_db19349c1927ed60_simple_seed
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
int calc(const char *s, const char *t) {
    int a = 0, b = 0, k = 1;
    for (int i = 0; s[i] != '\0'; ++i) {
        switch (s[i]) {
            case 'm': a += 1000 * k; k = 1; break;
            case 'c': a += 100 * k; k = 1; break;
            case 'x': a += 10 * k; k = 1; break;
            case 'i': a += k; k = 1; break;
            default: k = s[i] - '0'; break;
        }
    }
    k = 1;
    for (int i = 0; t[i] != '\0'; ++i) {
        switch (t[i]) {
            case 'm': b += 1000 * k; k = 1; break;
            case 'c': b += 100 * k; k = 1; break;
            case 'x': b += 10 * k; k = 1; break;
            case 'i': b += k; k = 1; break;
            default: k = t[i] - '0'; break;
        }
    }
    return a + b;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calc(const char *s, const char *t)
{
    int a = 0;
    int b = 0;

    {
        int n = 0;
        while (s[n] != '\0') {
            ++n;
        }

        if (n > 0) {
            const size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
            uint8_t prev0 = (uint8_t)'m';

            int idx = 0;
            while (idx < n) {
                const size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
                const vuint8m1_t vcur = __riscv_vle8_v_u8m1((const uint8_t *)(s + idx), vl);
                const vuint8m1_t vprev = __riscv_vslide1up_vx_u8m1(vcur, prev0, vl);
                prev0 = (uint8_t)s[idx + (int)vl - 1];

                const vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'m', vl);
                const vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'c', vl);
                const vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'x', vl);
                const vbool8_t mi = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'i', vl);

                vint32m4_t w = __riscv_vmv_v_x_i32m4(0, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(1000, vl), mm, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(100, vl), mc, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(10, vl), mx, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(1, vl), mi, vl);

                vbool8_t mp = __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'m', vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'c', vl), vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'x', vl), vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'i', vl), vl);

                const vuint8m1_t vsub = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
                const vuint16m2_t vsub16 = __riscv_vzext_vf2_u16m2(vsub, vl);
                const vuint32m4_t vsub32 = __riscv_vzext_vf2_u32m4(vsub16, vl);
                const vint32m4_t mult_base = __riscv_vreinterpret_v_u32m4_i32m4(vsub32);
                const vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
                const vint32m4_t mult = __riscv_vmerge_vvm_i32m4(mult_base, vone, mp, vl);

                const vint32m4_t contrib = __riscv_vmul_vv_i32m4(w, mult, vl);
                vacc = __riscv_vadd_vv_i32m4(vacc, contrib, vl);
                idx += (int)vl;
            }

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            const vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
            a += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    {
        int n = 0;
        while (t[n] != '\0') {
            ++n;
        }

        if (n > 0) {
            const size_t vlmax = __riscv_vsetvl_e8m1((size_t)n);
            vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
            uint8_t prev0 = (uint8_t)'m';

            int idx = 0;
            while (idx < n) {
                const size_t vl = __riscv_vsetvl_e8m1((size_t)(n - idx));
                const vuint8m1_t vcur = __riscv_vle8_v_u8m1((const uint8_t *)(t + idx), vl);
                const vuint8m1_t vprev = __riscv_vslide1up_vx_u8m1(vcur, prev0, vl);
                prev0 = (uint8_t)t[idx + (int)vl - 1];

                const vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'m', vl);
                const vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'c', vl);
                const vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'x', vl);
                const vbool8_t mi = __riscv_vmseq_vx_u8m1_b8(vcur, (uint8_t)'i', vl);

                vint32m4_t w = __riscv_vmv_v_x_i32m4(0, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(1000, vl), mm, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(100, vl), mc, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(10, vl), mx, vl);
                w = __riscv_vmerge_vvm_i32m4(w, __riscv_vmv_v_x_i32m4(1, vl), mi, vl);

                vbool8_t mp = __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'m', vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'c', vl), vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'x', vl), vl);
                mp = __riscv_vmor_mm_b8(mp, __riscv_vmseq_vx_u8m1_b8(vprev, (uint8_t)'i', vl), vl);

                const vuint8m1_t vsub = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
                const vuint16m2_t vsub16 = __riscv_vzext_vf2_u16m2(vsub, vl);
                const vuint32m4_t vsub32 = __riscv_vzext_vf2_u32m4(vsub16, vl);
                const vint32m4_t mult_base = __riscv_vreinterpret_v_u32m4_i32m4(vsub32);
                const vint32m4_t vone = __riscv_vmv_v_x_i32m4(1, vl);
                const vint32m4_t mult = __riscv_vmerge_vvm_i32m4(mult_base, vone, mp, vl);

                const vint32m4_t contrib = __riscv_vmul_vv_i32m4(w, mult, vl);
                vacc = __riscv_vadd_vv_i32m4(vacc, contrib, vl);
                idx += (int)vl;
            }

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
            const vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, vzero, vlmax);
            b += __riscv_vmv_x_s_i32m1_i32(red);
        }
    }

    return a + b;
}
