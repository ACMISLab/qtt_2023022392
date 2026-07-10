/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6096
 * Dataset record id: teacher::codenet_689b99b598ba8613_simple_seed::whitelist_strict_v1
 * sample_id: codenet_689b99b598ba8613_simple_seed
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
int validate_brackets_until_dot(const char *str) {
    int paren = 0;
    int bracket = 0;
    int ok = 1;
    for (int i = 0; str[i] != '\0' && str[i] != '.'; ++i) {
        char c = str[i];
        paren += (c == '(');
        paren -= (c == ')');
        bracket += (c == '[');
        bracket -= (c == ']');
        ok &= (paren >= 0);
        ok &= (bracket >= 0);
    }
    ok &= (paren == 0);
    ok &= (bracket == 0);
    return ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_brackets_until_dot(const char *str)
{
    int paren = 0;
    int bracket = 0;
    int ok = 1;

    const uint8_t *p = (const uint8_t *)str;
    size_t n = 0;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m1(64);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + n, vl);

        vbool8_t m_nul = __riscv_vmseq_vx_u8m1_b8(v, 0, vl);
        vbool8_t m_dot = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'.', vl);
        vbool8_t m_end = __riscv_vmor_mm_b8(m_nul, m_dot, vl);

        long pos = __riscv_vfirst_m_b8(m_end, vl);
        if (pos >= 0) {
            n += (size_t)pos;
            break;
        }
        n += vl;
    }

    for (size_t i = 0; i < n; ++i) {
        uint8_t c = p[i];
        paren += (c == (unsigned char)'(');
        paren -= (c == (unsigned char)')');
        bracket += (c == (unsigned char)'[');
        bracket -= (c == (unsigned char)']');
        ok &= (paren >= 0);
        ok &= (bracket >= 0);
    }

    ok &= (paren == 0);
    ok &= (bracket == 0);
    return ok;
}
