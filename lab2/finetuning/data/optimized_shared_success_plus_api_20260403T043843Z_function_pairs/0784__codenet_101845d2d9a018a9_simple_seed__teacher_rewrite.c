/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0784
 * Dataset record id: teacher::codenet_101845d2d9a018a9_simple_seed::grounded_direct_v1
 * sample_id: codenet_101845d2d9a018a9_simple_seed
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
int solve(const char *str, int n) {
    int round = 0;
    int square = 0;
    int ok = 1;
    for (int i = 0; i < n; ++i) {
        char c = str[i];
        int add_round = (c == '(');
        int sub_round = (c == ')');
        int add_square = (c == '[');
        int sub_square = (c == ']');
        round += add_round - sub_round;
        square += add_square - sub_square;
        ok &= (round >= 0);
        ok &= (square >= 0);
    }
    return ok && (round == 0) && (square == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *str, int n)
{
    if (n <= 0) {
        return 1;
    }

    int round = 0;
    int square = 0;

    const unsigned char *p = (const unsigned char *)str;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t vc = __riscv_vle8_v_u8m1(p + i, vl);

        vbool8_t m_lp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vl);
        vbool8_t m_rp = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vl);
        vbool8_t m_lb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vl);
        vbool8_t m_rb = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vl);

        const vint8m1_t vzero8 = __riscv_vmv_v_x_i8m1(0, vl);
        vint8m1_t add_r8 = __riscv_vmerge_vxm_i8m1(vzero8, 1, m_lp, vl);
        vint8m1_t sub_r8 = __riscv_vmerge_vxm_i8m1(vzero8, 1, m_rp, vl);
        vint8m1_t add_s8 = __riscv_vmerge_vxm_i8m1(vzero8, 1, m_lb, vl);
        vint8m1_t sub_s8 = __riscv_vmerge_vxm_i8m1(vzero8, 1, m_rb, vl);

        vint8m1_t dr8 = __riscv_vsub_vv_i8m1(add_r8, sub_r8, vl);
        vint8m1_t ds8 = __riscv_vsub_vv_i8m1(add_s8, sub_s8, vl);

        vint16m2_t dr16 = __riscv_vwcvt_x_x_v_i16m2(dr8, vl);
        vint16m2_t ds16 = __riscv_vwcvt_x_x_v_i16m2(ds8, vl);
        vint32m4_t dr = __riscv_vwcvt_x_x_v_i32m4(dr16, vl);
        vint32m4_t ds = __riscv_vwcvt_x_x_v_i32m4(ds16, vl);

        const vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vl);

        vint32m4_t pr = dr;
        vint32m4_t ps = ds;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m4_t sr = __riscv_vslideup_vx_i32m4(vzero32, pr, shift, vl);
            vint32m4_t ss = __riscv_vslideup_vx_i32m4(vzero32, ps, shift, vl);
            pr = __riscv_vadd_vv_i32m4(pr, sr, vl);
            ps = __riscv_vadd_vv_i32m4(ps, ss, vl);
        }

        vint32m4_t pr_adj = __riscv_vadd_vx_i32m4(pr, round, vl);
        vint32m4_t ps_adj = __riscv_vadd_vx_i32m4(ps, square, vl);

        vbool8_t neg_r = __riscv_vmslt_vx_i32m4_b8(pr_adj, 0, vl);
        vbool8_t neg_s = __riscv_vmslt_vx_i32m4_b8(ps_adj, 0, vl);
        if (__riscv_vcpop_m_b8(neg_r, vl) != 0) {
            return 0;
        }
        if (__riscv_vcpop_m_b8(neg_s, vl) != 0) {
            return 0;
        }

        vint32m4_t rsum_v = __riscv_vslidedown_vx_i32m4(pr, vl - 1, vl);
        vint32m4_t ssum_v = __riscv_vslidedown_vx_i32m4(ps, vl - 1, vl);

        int32_t rsum = 0;
        int32_t ssum = 0;
        __riscv_vse32_v_i32m4(&rsum, rsum_v, 1);
        __riscv_vse32_v_i32m4(&ssum, ssum_v, 1);

        round += (int)rsum;
        square += (int)ssum;

        i += (int)vl;
    }

    return (round == 0) && (square == 0);
}
