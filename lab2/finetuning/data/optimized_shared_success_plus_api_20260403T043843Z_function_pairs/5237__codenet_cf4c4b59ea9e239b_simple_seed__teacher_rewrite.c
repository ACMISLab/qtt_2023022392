/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5237
 * Dataset record id: teacher::codenet_cf4c4b59ea9e239b_simple_seed::grounded_direct_v1
 * sample_id: codenet_cf4c4b59ea9e239b_simple_seed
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
char *subtract_decimal_strings(const char *restrict a, const char *restrict b, int n, char *restrict out) {
    int c = 0;
    for (int i = 1; i <= n; ++i) {
        int idx = n - i;
        int res = (int)a[idx] - (int)b[idx] - c;
        int neg = (res < 0);
        res += neg * 10;
        c = neg;
        out[idx] = (char)(res + '0');
    }
    out[n] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *subtract_decimal_strings(const char *restrict a, const char *restrict b, int n, char *restrict out)
{
    if (n <= 0) {
        out[0] = '\0';
        return out;
    }

    int borrow = 0;
    int idx = n - 1;
    const ptrdiff_t rev_stride = (ptrdiff_t)-1;

    while (idx >= 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(idx + 1));

        vint8m1_t va = __riscv_vlse8_v_i8m1((const int8_t *)(a + idx), rev_stride, vl);
        vint8m1_t vb = __riscv_vlse8_v_i8m1((const int8_t *)(b + idx), rev_stride, vl);
        vint8m1_t vdiff = __riscv_vsub_vv_i8m1(va, vb, vl);

        vbool8_t m_gen = __riscv_vmslt_vx_i8m1_b8(vdiff, 0, vl);
        vbool8_t m_prop = __riscv_vmseq_vx_i8m1_b8(vdiff, 0, vl);

        vint8m1_t vzero = __riscv_vmv_v_x_i8m1(0, vl);
        vint8m1_t vG = __riscv_vadd_vx_i8m1_mu(m_gen, vzero, vzero, (int8_t)1, vl);
        vint8m1_t vP = __riscv_vadd_vx_i8m1_mu(m_prop, vzero, vzero, (int8_t)1, vl);

        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        for (size_t d = 1; d < vl; d <<= 1) {
            vuint8m1_t vsh = __riscv_vsub_vx_u8m1(vid, (uint8_t)d, vl);
            vint8m1_t vGsh = __riscv_vrgather_vv_i8m1(vG, vsh, vl);
            vint8m1_t vPsh = __riscv_vrgather_vv_i8m1(vP, vsh, vl);

            vG = __riscv_vor_vv_i8m1(vG, __riscv_vand_vv_i8m1(vP, vGsh, vl), vl);

            vint8m1_t vPnew = __riscv_vand_vv_i8m1(vP, vPsh, vl);
            vbool8_t m_up = __riscv_vmsgeu_vx_u8m1_b8(vid, (uint8_t)d, vl);
            vP = __riscv_vadd_vx_i8m1_mu(m_up, vP, vPnew, (int8_t)0, vl);
        }

        vint8m1_t vborrow_out = borrow ? __riscv_vor_vv_i8m1(vG, vP, vl) : vG;

        vuint8m1_t vprev = __riscv_vsub_vx_u8m1(vid, (uint8_t)1, vl);
        vint8m1_t vborrow_in = __riscv_vrgather_vv_i8m1(vborrow_out, vprev, vl);
        if (borrow) {
            vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vid, (uint8_t)0, vl);
            vborrow_in = __riscv_vadd_vx_i8m1_mu(m0, vborrow_in, vborrow_in, (int8_t)1, vl);
        }

        vint8m1_t vres = __riscv_vsub_vv_i8m1(vdiff, vborrow_in, vl);
        vbool8_t m_neg = __riscv_vmslt_vx_i8m1_b8(vres, 0, vl);
        vres = __riscv_vadd_vx_i8m1_mu(m_neg, vres, vres, (int8_t)10, vl);

        vint8m1_t vout = __riscv_vadd_vx_i8m1(vres, (int8_t)'0', vl);
        __riscv_vsse8_v_i8m1((int8_t *)(out + idx), rev_stride, vout, vl);

        size_t vl1 = __riscv_vsetvl_e8m1((size_t)1);
        vint8m1_t vlast = __riscv_vslidedown_vx_i8m1(vborrow_out, vl - 1, vl1);
        borrow = (int)__riscv_vmv_x_s_i8m1_i8(vlast);

        idx -= (int)vl;
    }

    out[n] = '\0';
    return out;
}
