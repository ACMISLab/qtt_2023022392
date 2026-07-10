/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0917
 * Dataset record id: teacher::codenet_1b7e3206d992499c_simple_seed::grounded_direct_v1
 * sample_id: codenet_1b7e3206d992499c_simple_seed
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
int solve(char *str, int p, char c) {
    int match = -1;
    for (int i = p + 1; str[i] != '\0'; ++i) {
        char ch = str[i];
        if (match < 0 && ch == c && (ch == ')' || ch == ']')) {
            match = i;
        }
    }
    if (match >= 0) {
        str[p] = ' ';
        str[match] = ' ';
        return 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(char *str, int p, char c)
{
    if (c != ')' && c != ']') {
        return 0;
    }

    int i = p + 1;
    for (;;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)256);
        const int8_t *base = (const int8_t *)(str + i);

        vint8m8_t v = __riscv_vle8_v_i8m8(base, vl);
        vbool1_t m_zero = __riscv_vmseq_vx_i8m8_b1(v, (int8_t)0, vl);
        vbool1_t m_c = __riscv_vmseq_vx_i8m8_b1(v, (int8_t)c, vl);
        vbool1_t m_hit = __riscv_vmor_mm_b1(m_zero, m_c, vl);

        long idx = __riscv_vfirst_m_b1(m_hit, vl);
        if (idx >= 0) {
            char ch = str[i + (int)idx];
            if (ch == c) {
                int match = i + (int)idx;
                str[p] = ' ';
                str[match] = ' ';
                return 1;
            }
            return 0;
        }

        i += (int)vl;
    }
}
