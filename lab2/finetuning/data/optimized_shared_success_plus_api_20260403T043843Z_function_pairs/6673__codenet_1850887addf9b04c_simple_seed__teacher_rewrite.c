/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6673
 * Dataset record id: teacher::codenet_1850887addf9b04c_simple_seed::grounded_direct_v1
 * sample_id: codenet_1850887addf9b04c_simple_seed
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
int validate_brackets_scalar(const char *s, int n, char *stack_buf) {
    int top = 1;
    int ok = 1;
    stack_buf[0] = '!';
    for (int i = 0; i < n; ++i) {
        char c = s[i];
        if (c == '(' || c == '[') {
            if (ok) {
                stack_buf[top] = c;
                top += 1;
            }
        } else if (c == ')' || c == ']') {
            char t = stack_buf[top - 1];
            int can_pop = top > 1;
            int match = (c == ')' && t == '(') || (c == ']' && t == '[');
            if (ok && can_pop && match) {
                top -= 1;
            } else {
                ok = 0;
            }
        }
    }
    return ok && top == 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_brackets_scalar(const char *s, int n, char *stack_buf)
{
    int top = 1;
    int ok = 1;
    stack_buf[0] = '!';

    const uint8_t *sp = (const uint8_t *)(const void *)s;
    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vc = __riscv_vle8_v_u8m1(sp + (size_t)i, vl);

        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'(', vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)'[', vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)')', vl);
        vbool8_t m4 = __riscv_vmseq_vx_u8m1_b8(vc, (uint8_t)']', vl);

        vbool8_t m12 = __riscv_vmor_mm_b8(m1, m2, vl);
        vbool8_t m34 = __riscv_vmor_mm_b8(m3, m4, vl);
        vbool8_t mbr = __riscv_vmor_mm_b8(m12, m34, vl);

        long pos = __riscv_vfirst_m_b8(mbr, vl);
        if (pos < 0) {
            i += (int)vl;
            continue;
        }

        i += (int)pos;
        char c = s[i];
        if (c == '(' || c == '[') {
            if (ok) {
                stack_buf[top] = c;
                top += 1;
            }
        } else if (c == ')' || c == ']') {
            char t = stack_buf[top - 1];
            int can_pop = top > 1;
            int match = (c == ')' && t == '(') || (c == ']' && t == '[');
            if (ok && can_pop && match) {
                top -= 1;
            } else {
                ok = 0;
                break;
            }
        }
        i += 1;
    }

    return ok && top == 1;
}
