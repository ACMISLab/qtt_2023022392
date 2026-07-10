/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6951
 * Dataset record id: teacher::codenet_8c19f992779a88bd_simple_seed::grounded_direct_v1
 * sample_id: codenet_8c19f992779a88bd_simple_seed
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
int f(const char *s, int n) {
    int res = 0;
    for (int i = n - 1; i >= 0; --i) {
        char ch = s[i];
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) {
            int t = 1;
            switch (ch) {
                case 'x': t = 10; break;
                case 'c': t = 100; break;
                case 'm': t = 1000; break;
                default: break;
            }
            if (i > 0 && s[i - 1] >= '0' && s[i - 1] <= '9') {
                t *= s[i - 1] - '0';
            }
            res += t;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int f(const char *s, int n)
{
    if (n <= 0) {
        return 0;
    }

    int res = 0;

    {
        char ch = s[0];
        if (((unsigned char)(ch - 'a') <= (unsigned char)('z' - 'a')) ||
            ((unsigned char)(ch - 'A') <= (unsigned char)('Z' - 'A'))) {
            int t = 1;
            if (ch == 'x') {
                t = 10;
            } else if (ch == 'c') {
                t = 100;
            } else if (ch == 'm') {
                t = 1000;
            }
            res += t;
        }
    }

    if (n == 1) {
        return res;
    }

    const unsigned char *p = (const unsigned char *)s;
    int i = 1;

    size_t vl = __riscv_vsetvl_e8m1((size_t)(n - 1));
    vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vl);

    for (; i + (int)vl <= n; i += (int)vl) {
        vuint8m1_t cur = __riscv_vle8_v_u8m1(p + i, vl);
        vuint8m1_t prev = __riscv_vle8_v_u8m1(p + i - 1, vl);

        vbool8_t cur_lt_a = __riscv_vmsltu_vx_u8m1_b8(cur, (unsigned char)'a', vl);
        vbool8_t cur_ge_a = __riscv_vmnot_m_b8(cur_lt_a, vl);
        vbool8_t cur_lt_zp1 =
            __riscv_vmsltu_vx_u8m1_b8(cur, (unsigned char)('z' + 1), vl);
        vbool8_t is_lower = __riscv_vmand_mm_b8(cur_ge_a, cur_lt_zp1, vl);

        vbool8_t cur_lt_A = __riscv_vmsltu_vx_u8m1_b8(cur, (unsigned char)'A', vl);
        vbool8_t cur_ge_A = __riscv_vmnot_m_b8(cur_lt_A, vl);
        vbool8_t cur_lt_Zp1 =
            __riscv_vmsltu_vx_u8m1_b8(cur, (unsigned char)('Z' + 1), vl);
        vbool8_t is_upper = __riscv_vmand_mm_b8(cur_ge_A, cur_lt_Zp1, vl);

        vbool8_t is_letter = __riscv_vmor_mm_b8(is_lower, is_upper, vl);

        vint32m4_t t = __riscv_vmv_v_x_i32m4(0, vl);
        t = __riscv_vmerge_vxm_i32m4(t, 1, is_letter, vl);

        vbool8_t is_x = __riscv_vmseq_vx_u8m1_b8(cur, (unsigned char)'x', vl);
        vbool8_t is_c = __riscv_vmseq_vx_u8m1_b8(cur, (unsigned char)'c', vl);
        vbool8_t is_m = __riscv_vmseq_vx_u8m1_b8(cur, (unsigned char)'m', vl);
        t = __riscv_vmerge_vxm_i32m4(t, 10, is_x, vl);
        t = __riscv_vmerge_vxm_i32m4(t, 100, is_c, vl);
        t = __riscv_vmerge_vxm_i32m4(t, 1000, is_m, vl);

        vbool8_t prev_lt_0 = __riscv_vmsltu_vx_u8m1_b8(prev, (unsigned char)'0', vl);
        vbool8_t prev_ge_0 = __riscv_vmnot_m_b8(prev_lt_0, vl);
        vbool8_t prev_lt_10 =
            __riscv_vmsltu_vx_u8m1_b8(prev, (unsigned char)('9' + 1), vl);
        vbool8_t prev_digit = __riscv_vmand_mm_b8(prev_ge_0, prev_lt_10, vl);

        vuint8m1_t digit8 = __riscv_vsub_vx_u8m1(prev, (unsigned char)'0', vl);
        vuint16m2_t digit16 = __riscv_vwaddu_vx_u16m2(digit8, 0, vl);
        vuint32m4_t digit32 = __riscv_vwaddu_vx_u32m4(digit16, 0, vl);
        vint32m4_t digit_i32 = __riscv_vreinterpret_v_u32m4_i32m4(digit32);
        vint32m4_t factor = __riscv_vmv_v_x_i32m4(1, vl);
        factor = __riscv_vmerge_vvm_i32m4(factor, digit_i32, prev_digit, vl);
        t = __riscv_vmul_vv_i32m4(t, factor, vl);

        vacc = __riscv_vadd_vv_i32m4(vacc, t, vl);
    }

    for (; i < n; ++i) {
        char ch = s[i];
        if (((unsigned char)(ch - 'a') <= (unsigned char)('z' - 'a')) ||
            ((unsigned char)(ch - 'A') <= (unsigned char)('Z' - 'A'))) {
            int t = 1;
            if (ch == 'x') {
                t = 10;
            } else if (ch == 'c') {
                t = 100;
            } else if (ch == 'm') {
                t = 1000;
            }
            unsigned char prev = (unsigned char)s[i - 1];
            if ((unsigned char)(prev - '0') <= (unsigned char)('9' - '0')) {
                t *= (int)(prev - '0');
            }
            res += t;
        }
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t sum = __riscv_vredsum_vs_i32m4_i32m1(vacc, z, vl);
    res += __riscv_vmv_x_s_i32m1_i32(sum);

    return res;
}
