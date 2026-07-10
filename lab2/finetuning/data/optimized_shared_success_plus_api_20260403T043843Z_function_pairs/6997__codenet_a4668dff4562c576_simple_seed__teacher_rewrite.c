/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6997
 * Dataset record id: teacher::codenet_a4668dff4562c576_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4668dff4562c576_simple_seed
 * split: val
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
int get_value(const char *s) {
    int val = 0;
    int tmp = 1;
    int i;
    for (i = 0; s[i] != '\0'; ++i) {
        char ch = s[i];
        if (ch >= '2' && ch <= '9') {
            tmp = ch - '0';
        } else {
            switch (ch) {
                case 'm': val += tmp * 1000; break;
                case 'c': val += tmp * 100; break;
                case 'x': val += tmp * 10; break;
                case 'i': val += tmp; break;
                default: break;
            }
            tmp = 1;
        }
    }
    return val;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int get_value(const char *s)
{
    size_t n = 0;
    while (s[n] != '\0') {
        ++n;
    }
    if (n == 0) {
        return 0;
    }

    const uint8_t *p = (const uint8_t *)(const void *)s;
    size_t i = 0;
    uint8_t prev = 0;

    size_t vlmax = __riscv_vsetvl_e8m1(n);
    vuint32m4_t vacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);

        vuint8m1_t vch = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t vprev = __riscv_vslide1up_vx_u8m1(vch, prev, vl);
        prev = p[i + vl - 1];

        vbool8_t mge2 = __riscv_vmsgeu_vx_u8m1_b8(vprev, (uint8_t)'2', vl);
        vbool8_t mle9 = __riscv_vmsleu_vx_u8m1_b8(vprev, (uint8_t)'9', vl);
        vbool8_t mdig = __riscv_vmand_mm_b8(mge2, mle9, vl);

        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        vuint8m1_t vdig = __riscv_vsub_vx_u8m1(vprev, (uint8_t)'0', vl);
        vuint8m1_t vmult8 = __riscv_vmerge_vvm_u8m1(vone, vdig, mdig, vl);
        vuint16m2_t vmult16 = __riscv_vwaddu_vx_u16m2(vmult8, 0, vl);

        vbool8_t mm = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'m', vl);
        vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'c', vl);
        vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'x', vl);
        vbool8_t mi = __riscv_vmseq_vx_u8m1_b8(vch, (uint8_t)'i', vl);

        vacc = __riscv_vwmaccu_vx_u32m4_m(mm, vacc, 1000, vmult16, vl);
        vacc = __riscv_vwmaccu_vx_u32m4_m(mc, vacc, 100, vmult16, vl);
        vacc = __riscv_vwmaccu_vx_u32m4_m(mx, vacc, 10, vmult16, vl);
        vacc = __riscv_vwmaccu_vx_u32m4_m(mi, vacc, 1, vmult16, vl);

        i += vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, 1);
    vuint32m1_t red = __riscv_vredsum_vs_u32m4_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(red);
}
