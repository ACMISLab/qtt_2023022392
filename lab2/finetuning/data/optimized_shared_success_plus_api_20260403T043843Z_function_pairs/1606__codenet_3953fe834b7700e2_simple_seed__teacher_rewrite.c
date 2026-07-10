/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1606
 * Dataset record id: teacher::codenet_3953fe834b7700e2_simple_seed::grounded_direct_v1
 * sample_id: codenet_3953fe834b7700e2_simple_seed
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
int is_balanced(const char *str, int s, int n) {
    char close = (str[s] == '(') ? ')' : ((str[s] == '[') ? ']' : '\0');
    int result = -1;
    for (int i = s + 1; i < n; ++i) {
        char c = str[i];
        int is_close = (c == ')') || (c == ']');
        int take = (result < 0) && is_close;
        result = take ? ((c == close) ? i : -2) : result;
    }
    return (result >= 0) ? result : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_balanced(const char *str, int s, int n)
{
    char close = (str[s] == '(') ? ')' : ((str[s] == '[') ? ']' : '\0');
    if (close == '\0') {
        return -1;
    }

    int i = s + 1;
    if (i >= n) {
        return -1;
    }

    const uint8_t *p = (const uint8_t *)(str + i);
    size_t base = 0;
    size_t len = (size_t)(n - i);

    while (base < len) {
        size_t vl = __riscv_vsetvl_e8m1(len - base);
        vuint8m1_t v = __riscv_vle8_v_u8m1(p + base, vl);

        vbool8_t m_rparen = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl);
        vbool8_t m_rbrack = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl);
        vbool8_t m_close = __riscv_vmor_mm_b8(m_rparen, m_rbrack, vl);

        long first = __riscv_vfirst_m_b8(m_close, vl);
        if (first >= 0) {
            size_t pos = base + (size_t)first;
            unsigned char c = (unsigned char)p[pos];
            return (c == (unsigned char)close) ? (i + (int)pos) : -1;
        }

        base += vl;
    }

    return -1;
}
