/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3561
 * Dataset record id: teacher::codenet_888509faea8bdc31_simple_seed::grounded_direct_v1
 * sample_id: codenet_888509faea8bdc31_simple_seed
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
int prefix_bracket_ok(const char *s, int f, int e) {
    int seen_open = 0;
    int bad = 0;
    for (int i = f; i < e; ++i) {
        char c = s[i];
        int is_open = (c == '(') | (c == '[');
        int is_close = (c == ')') | (c == ']');
        bad |= is_close & (seen_open == 0);
        seen_open |= is_open;
    }
    return bad == 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prefix_bracket_ok(const char *s, int f, int e)
{
    if (f >= e) {
        return 1;
    }

    for (int i = f; i < e; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(e - i));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(s + i), vl);

        vbool8_t m_open0 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'(', vl);
        vbool8_t m_open1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'[', vl);
        vbool8_t m_close0 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl);
        vbool8_t m_close1 = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl);

        vbool8_t m_open = __riscv_vmor_mm_b8(m_open0, m_open1, vl);
        vbool8_t m_close = __riscv_vmor_mm_b8(m_close0, m_close1, vl);

        vbool8_t m_any = __riscv_vmor_mm_b8(m_open, m_close, vl);
        long first = __riscv_vfirst_m_b8(m_any, vl);
        if (first >= 0) {
            unsigned char c = (unsigned char)s[i + (int)first];
            return (c == (unsigned char)')' || c == (unsigned char)']') ? 0 : 1;
        }

        i += (int)vl;
    }

    return 1;
}
