/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4690
 * Dataset record id: teacher::codenet_b5d162a8a7dd5d55_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5d162a8a7dd5d55_simple_seed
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
int toInt(const char *num, int len, const char dig[4]) {
    int ans = 0;
    int coef = 1;
    for (int i = 0; i < len; ++i) {
        char ch = num[i];
        if (ch >= '2' && ch <= '9') {
            coef = ch - '0';
        } else {
            int place = 1;
            for (int j = 0; j < 4; ++j) {
                ans += (dig[j] == ch) * coef * place;
                place *= 10;
            }
            coef = 1;
        }
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toInt(const char *num, int len, const char dig[4])
{
    if (len <= 0) {
        return 0;
    }

    const unsigned char d0 = (unsigned char)dig[0];
    const unsigned char d1 = (unsigned char)dig[1];
    const unsigned char d2 = (unsigned char)dig[2];
    const unsigned char d3 = (unsigned char)dig[3];

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

    unsigned char prev_digit_val = 0;

    size_t i = 0;
    while (i < (size_t)len) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)len - i);

        const unsigned char *sp = (const unsigned char *)(num + i);
        vuint8m1_t vch = __riscv_vle8_v_u8m1(sp, vl);

        vbool8_t mge2 = __riscv_vmsgeu_vx_u8m1_b8(vch, (unsigned char)'2', vl);
        vbool8_t mle9 = __riscv_vmsleu_vx_u8m1_b8(vch, (unsigned char)'9', vl);
        vbool8_t mdigit = __riscv_vmand_mm_b8(mge2, mle9, vl);
        vbool8_t mnondigit = __riscv_vmnot_m_b8(mdigit, vl);

        const vuint8m1_t vzero8 = __riscv_vmv_v_x_u8m1(0, vl);
        vuint8m1_t vdig = __riscv_vsub_vx_u8m1(vch, (unsigned char)'0', vl);
        vuint8m1_t vdig_masked = __riscv_vmerge_vvm_u8m1(vzero8, vdig, mdigit, vl);

        vuint8m1_t prev_dval = __riscv_vslide1up_vx_u8m1(vdig_masked, prev_digit_val, vl);
        vbool8_t mprev_digit = __riscv_vmsne_vx_u8m1_b8(prev_dval, 0, vl);

        vuint8m1_t vmult = __riscv_vmv_v_x_u8m1(1, vl);
        vmult = __riscv_vmerge_vvm_u8m1(vmult, prev_dval, mprev_digit, vl);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vch, d0, vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vch, d1, vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vch, d2, vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vch, d3, vl);

        const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);
        vint32m4_t vweight = vzero32;
        vweight = __riscv_vadd_vv_i32m4(vweight, __riscv_vmerge_vxm_i32m4(vzero32, 1, m0, vl), vl);
        vweight = __riscv_vadd_vv_i32m4(vweight, __riscv_vmerge_vxm_i32m4(vzero32, 10, m1, vl), vl);
        vweight = __riscv_vadd_vv_i32m4(vweight, __riscv_vmerge_vxm_i32m4(vzero32, 100, m2, vl), vl);
        vweight = __riscv_vadd_vv_i32m4(vweight, __riscv_vmerge_vxm_i32m4(vzero32, 1000, m3, vl), vl);

        vuint32m4_t mult32_u = __riscv_vzext_vf4_u32m4(vmult, vl);
        vint32m4_t mult32 = __riscv_vreinterpret_v_u32m4_i32m4(mult32_u);
        vint32m4_t vprod = __riscv_vmul_vv_i32m4(vweight, mult32, vl);

        vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vzero32, vprod, mnondigit, vl);
        vacc = __riscv_vadd_vv_i32m4_tu(vacc, vacc, vcontrib, vl);

        unsigned char last = sp[vl - 1];
        if (last >= (unsigned char)'2' && last <= (unsigned char)'9') {
            prev_digit_val = (unsigned char)(last - (unsigned char)'0');
        } else {
            prev_digit_val = 0;
        }

        i += vl;
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(red);
}
