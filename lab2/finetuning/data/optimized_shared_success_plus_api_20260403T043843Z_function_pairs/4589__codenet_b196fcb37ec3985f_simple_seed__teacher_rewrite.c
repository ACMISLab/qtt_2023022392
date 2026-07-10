/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4589
 * Dataset record id: teacher::codenet_b196fcb37ec3985f_simple_seed::grounded_direct_v1
 * sample_id: codenet_b196fcb37ec3985f_simple_seed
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
int simple_seed(const char *s) {
    int ret = 0;
    int multiplier = 1;

    for (int i = 0; s[i] != '\0'; ++i) {
        if (s[i] >= '2' && s[i] <= '9') {
            multiplier = s[i] - '0';
        } else {
            ret += multiplier * (s[i] == 'm' ? 1000
                               : s[i] == 'c' ? 100
                               : s[i] == 'x' ? 10
                               : s[i] == 'i' ? 1
                               : 0);
            multiplier = 1;
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *s)
{
    static const int table[256] = {
        ['m'] = 1000,
        ['c'] = 100,
        ['x'] = 10,
        ['i'] = 1,
    };

    size_t len = 0;
    while (s[len] != '\0') {
        ++len;
    }
    if (len == 0) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    unsigned char prev_is_digit = 0;
    unsigned char prev_digit_val = 0;

    size_t i = 0;
    while (i < len) {
        size_t vl = __riscv_vsetvl_e8m1(len - i);

        const unsigned char *sp = (const unsigned char *)(s + i);
        vuint8m1_t vch = __riscv_vle8_v_u8m1(sp, vl);

        vbool8_t mge2 = __riscv_vmsgeu_vx_u8m1_b8(vch, (unsigned char)'2', vl);
        vbool8_t mle9 = __riscv_vmsleu_vx_u8m1_b8(vch, (unsigned char)'9', vl);
        vbool8_t mdigit = __riscv_vmand_mm_b8(mge2, mle9, vl);
        vbool8_t mnondigit = __riscv_vmnot_m_b8(mdigit, vl);

        const vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
        const vuint8m1_t vone8 = __riscv_vmv_v_x_u8m1(1, vl);

        vuint8m1_t vdig = __riscv_vsub_vx_u8m1(vch, (unsigned char)'0', vl);
        vuint8m1_t vdig_masked = __riscv_vmerge_vvm_u8m1(vzero8, vdig, mdigit, vl);

        vuint8m1_t mdigit_u8 = __riscv_vmerge_vvm_u8m1(vzero8, vone8, mdigit, vl);
        vuint8m1_t prev_digit_u8 = __riscv_vslide1up_vx_u8m1(mdigit_u8, prev_is_digit, vl);
        vbool8_t mprev_digit = __riscv_vmsne_vx_u8m1_b8(prev_digit_u8, 0, vl);

        vuint8m1_t prev_dval = __riscv_vslide1up_vx_u8m1(vdig_masked, prev_digit_val, vl);
        vuint8m1_t vmult = __riscv_vmv_v_x_u8m1(1, vl);
        vmult = __riscv_vmerge_vvm_u8m1(vmult, prev_dval, mprev_digit, vl);

        vuint32m4_t idx32 = __riscv_vzext_vf4_u32m4(vch, vl);
        idx32 = __riscv_vsll_vx_u32m4(idx32, 2, vl);
        vint32m4_t vtab = __riscv_vluxei32_v_i32m4(table, idx32, vl);

        vuint32m4_t mult32_u = __riscv_vzext_vf4_u32m4(vmult, vl);
        vint32m4_t mult32 = __riscv_vreinterpret_v_u32m4_i32m4(mult32_u);
        vint32m4_t vprod = __riscv_vmul_vv_i32m4(vtab, mult32, vl);

        const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vzero32, vprod, mnondigit, vl);
        vacc = __riscv_vadd_vv_i32m4_tu(vacc, vacc, vcontrib, vl);

        unsigned char last = sp[vl - 1];
        if (last >= (unsigned char)'2' && last <= (unsigned char)'9') {
            prev_is_digit = 1;
            prev_digit_val = (unsigned char)(last - (unsigned char)'0');
        } else {
            prev_is_digit = 0;
            prev_digit_val = 0;
        }

        i += vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
