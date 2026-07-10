/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2186
 * Dataset record id: teacher::codenet_4f79eac117f8f604_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f79eac117f8f604_simple_seed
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
int solve(const char *s, int n) {
    int balance_round = 0;
    int balance_square = 0;
    int invalid = 0;
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        int open_round = (c == '(');
        int close_round = (c == ')');
        int open_square = (c == '[');
        int close_square = (c == ']');
        balance_round += open_round - close_round;
        balance_square += open_square - close_square;
        invalid += (balance_round < 0) | (balance_square < 0);
    }
    return (invalid == 0) && (balance_round == 0) && (balance_square == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const char *s, int n)
{
    int balance_round = 0;
    int balance_square = 0;

    for (int i = 0; i < n;) {
        size_t vl8 = __riscv_vsetvl_e8m2((size_t)(n - i));
        vuint8m2_t vc = __riscv_vle8_v_u8m2((const uint8_t *)(s + i), vl8);

        vbool4_t m_or = __riscv_vmseq_vx_u8m2_b4(vc, (uint8_t)'(', vl8);
        vbool4_t m_cr = __riscv_vmseq_vx_u8m2_b4(vc, (uint8_t)')', vl8);
        vbool4_t m_os = __riscv_vmseq_vx_u8m2_b4(vc, (uint8_t)'[', vl8);
        vbool4_t m_cs = __riscv_vmseq_vx_u8m2_b4(vc, (uint8_t)']', vl8);

        size_t vl = __riscv_vsetvl_e32m8(vl8);
        vint32m8_t zero = __riscv_vmv_v_x_i32m8(0, vl);

        vint32m8_t open_r = __riscv_vmerge_vxm_i32m8(zero, 1, m_or, vl);
        vint32m8_t close_r = __riscv_vmerge_vxm_i32m8(zero, 1, m_cr, vl);
        vint32m8_t open_s = __riscv_vmerge_vxm_i32m8(zero, 1, m_os, vl);
        vint32m8_t close_s = __riscv_vmerge_vxm_i32m8(zero, 1, m_cs, vl);

        vint32m8_t pr = __riscv_vsub_vv_i32m8(open_r, close_r, vl);
        vint32m8_t ps = __riscv_vsub_vv_i32m8(open_s, close_s, vl);

        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m8_t sr = __riscv_vslideup_vx_i32m8(zero, pr, off, vl);
            pr = __riscv_vadd_vv_i32m8(pr, sr, vl);

            vint32m8_t ss = __riscv_vslideup_vx_i32m8(zero, ps, off, vl);
            ps = __riscv_vadd_vv_i32m8(ps, ss, vl);
        }

        vint32m8_t brv = __riscv_vadd_vx_i32m8(pr, balance_round, vl);
        vint32m8_t bsv = __riscv_vadd_vx_i32m8(ps, balance_square, vl);
        vbool4_t neg_r = __riscv_vmslt_vx_i32m8_b4(brv, 0, vl);
        vbool4_t neg_s = __riscv_vmslt_vx_i32m8_b4(bsv, 0, vl);
        if ((__riscv_vcpop_m_b4(neg_r, vl) | __riscv_vcpop_m_b4(neg_s, vl)) != 0) {
            return 0;
        }

        vint32m8_t last_r = __riscv_vslidedown_vx_i32m8(pr, vl - 1, vl);
        vint32m8_t last_s = __riscv_vslidedown_vx_i32m8(ps, vl - 1, vl);
        int32_t sum_r = 0;
        int32_t sum_s = 0;
        __riscv_vse32_v_i32m8(&sum_r, last_r, 1);
        __riscv_vse32_v_i32m8(&sum_s, last_s, 1);
        balance_round += (int)sum_r;
        balance_square += (int)sum_s;

        i += (int)vl;
    }

    return (balance_round == 0) && (balance_square == 0);
}
