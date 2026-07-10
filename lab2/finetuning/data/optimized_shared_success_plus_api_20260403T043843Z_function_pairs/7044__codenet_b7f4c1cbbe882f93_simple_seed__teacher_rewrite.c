/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7044
 * Dataset record id: teacher::codenet_b7f4c1cbbe882f93_simple_seed::grounded_direct_v1
 * sample_id: codenet_b7f4c1cbbe882f93_simple_seed
 * split: val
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
int simple_seed_score(const char *s, int n, const char c[4], const int t[4]) {
    int ret = 0;

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (s[i] == c[j]) {
                if (i == 0 || !(s[i - 1] >= '0' && s[i - 1] <= '9')) {
                    ret += t[j];
                } else {
                    ret += t[j] * (s[i - 1] - '0');
                }
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_score(const char *s, int n, const char c[4], const int t[4])
{
    int ret = 0;

    if (n <= 0) {
        return 0;
    }

    {
        char ch0 = s[0];
        for (int j = 0; j < 4; ++j) {
            if (ch0 == c[j]) {
                ret += t[j];
            }
        }
    }

    if (n > 1) {
        size_t vlmax = __riscv_vsetvl_e32m4((size_t)(n - 1));
        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);
        vint32m4_t vzero32 = __riscv_vmv_v_x_i32m4(0, vlmax);

        for (int i = 1; i < n; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));

            vint8m1_t vcur8 = __riscv_vle8_v_i8m1((const int8_t *)(s + i), vl);
            vint8m1_t vprev8 = __riscv_vle8_v_i8m1((const int8_t *)(s + i - 1), vl);

            vbool8_t m_prev_lt0 = __riscv_vmslt_vx_i8m1_b8(vprev8, (int8_t)'0', vl);
            vbool8_t m_prev_ge0 = __riscv_vmnot_m_b8(m_prev_lt0, vl);
            vbool8_t m_prev_le9 = __riscv_vmslt_vx_i8m1_b8(vprev8, (int8_t)('9' + 1), vl);
            vbool8_t m_digit = __riscv_vmand_mm_b8(m_prev_ge0, m_prev_le9, vl);

            vint32m4_t vprev32 = __riscv_vsext_vf4_i32m4(vprev8, vl);
            vint32m4_t vdig32 = __riscv_vsub_vx_i32m4(vprev32, (int32_t)'0', vl);

            for (int j = 0; j < 4; ++j) {
                vbool8_t m_match = __riscv_vmseq_vx_i8m1_b8(vcur8, (int8_t)c[j], vl);

                vint32m4_t vbase = __riscv_vmv_v_x_i32m4(t[j], vl);
                vint32m4_t vscaled = __riscv_vmul_vx_i32m4(vdig32, t[j], vl);
                vint32m4_t vsel = __riscv_vmerge_vvm_i32m4(vbase, vscaled, m_digit, vl);
                vint32m4_t vcontrib = __riscv_vmerge_vvm_i32m4(vzero32, vsel, m_match, vl);

                vacc = __riscv_vadd_vv_i32m4(vacc, vcontrib, vl);
            }

            i += (int)vl;
        }

        vint32m1_t v0red = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t red = __riscv_vredsum_vs_i32m4_i32m1(vacc, v0red, vlmax);
        ret += __riscv_vmv_x_s_i32m1_i32(red);
    }

    return ret;
}
