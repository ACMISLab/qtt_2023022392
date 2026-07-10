/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1172
 * Dataset record id: teacher::codenet_29d281882604d9cf_simple_seed::grounded_direct_v1
 * sample_id: codenet_29d281882604d9cf_simple_seed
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
int judge(char *str, int n) {
    int top = 0;
    int valid = 1;
    for (int i = 0; i < n; ++i) {
        char c = str[i];
        int is_open = (c == '(') || (c == '[');
        int is_close = (c == ')') || (c == ']');
        if (is_open && valid) {
            str[top] = c;
            top += 1;
        }
        if (is_close) {
            int has_item = top > 0;
            char open = has_item ? str[top - 1] : 0;
            int match = ((c == ')') && (open == '(')) || ((c == ']') && (open == '['));
            int can_pop = valid && has_item && match;
            top -= can_pop;
            valid = valid && can_pop;
        }
    }
    return valid && (top == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int judge(char *str, int n)
{
    int top = 0;
    int valid = 1;
    int i = 0;

    while (i < n && valid) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        const uint8_t *base = (const uint8_t *)(str + i);
        const vuint8m1_t v = __riscv_vle8_v_u8m1(base, vl);

        vbool8_t m_any = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'(', vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'[', vl);
        m_any = __riscv_vmor_mm_b8(m_any, m, vl);
        m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)')', vl);
        m_any = __riscv_vmor_mm_b8(m_any, m, vl);
        m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)']', vl);
        m_any = __riscv_vmor_mm_b8(m_any, m, vl);

        const long first = __riscv_vfirst_m_b8(m_any, vl);
        if (first < 0) {
            i += (int)vl;
            continue;
        }

        const int end = i + (int)vl;
        for (; i < end; ++i) {
            const char c = str[i];
            const int is_open = (c == '(') || (c == '[');
            const int is_close = (c == ')') || (c == ']');

            if (is_open) {
                str[top] = c;
                top += 1;
            } else if (is_close) {
                const int has_item = top > 0;
                const char open = has_item ? str[top - 1] : 0;
                const int match = ((c == ')') && (open == '(')) || ((c == ']') && (open == '['));
                if (has_item && match) {
                    top -= 1;
                } else {
                    valid = 0;
                    break;
                }
            }
        }
    }

    return valid && (top == 0);
}
