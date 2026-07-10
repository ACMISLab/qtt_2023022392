/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5249
 * Dataset record id: teacher::codenet_cfee7ed99ac18bbb_simple_seed::grounded_direct_v1
 * sample_id: codenet_cfee7ed99ac18bbb_simple_seed
 * split: train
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
int check_brackets_scalar(const char *restrict a, int n, char *restrict stack_buf) {
    int top = 0;
    int ok = 1;

    for (int i = 0; i < n; ++i) {
        char c = a[i];
        if (c == '(' || c == '[') {
            stack_buf[top++] = c;
        } else {
            char t = (top > 0) ? stack_buf[top - 1] : 0;
            int mismatch = (top == 0) || (c == ')' && t != '(') || (c == ']' && t != '[');
            ok = ok && !mismatch;
            if (!mismatch) {
                --top;
            }
        }
    }

    return ok && (top == 0);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int check_brackets_scalar(const char *restrict a, int n, char *restrict stack_buf)
{
    int top = 0;
    int ok = 1;

    if (n <= 0) {
        return 1;
    }

    const unsigned char *pa = (const unsigned char *)a;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t va = __riscv_vle8_v_u8m1(pa + (size_t)i, vl);

        unsigned char c0 = pa[i];

        if (c0 == (unsigned char)'(' || c0 == (unsigned char)'[') {
            vbool8_t m_lp = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)'(', vl);
            vbool8_t m_lb = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)'[', vl);
            vbool8_t m_open = __riscv_vmor_mm_b8(m_lp, m_lb, vl);

            vbool8_t m_not_open = __riscv_vmnot_m_b8(m_open, vl);
            long first_not = __riscv_vfirst_m_b8(m_not_open, vl);
            size_t run = (first_not < 0) ? vl : (size_t)first_not;
            if (run > 0) {
                __riscv_vse8_v_u8m1((unsigned char *)stack_buf + (size_t)top, va, run);
                top += (int)run;
                i += (int)run;
                continue;
            }
        } else if (c0 == (unsigned char)')') {
            vbool8_t m_rp = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)')', vl);
            vbool8_t m_not_rp = __riscv_vmnot_m_b8(m_rp, vl);
            long first_not = __riscv_vfirst_m_b8(m_not_rp, vl);
            size_t run = (first_not < 0) ? vl : (size_t)first_not;

            if (run > 0 && top >= (int)run) {
                vuint8m1_t vs = __riscv_vle8_v_u8m1((const unsigned char *)stack_buf + (size_t)(top - (int)run), run);
                vbool8_t m_match = __riscv_vmseq_vx_u8m1_b8(vs, (unsigned char)'(', run);
                size_t cnt = __riscv_vcpop_m_b8(m_match, run);
                if (cnt == run) {
                    top -= (int)run;
                    i += (int)run;
                    continue;
                }
            }

            for (size_t k = 0; k < run && i < n; ++k, ++i) {
                char t = (top > 0) ? stack_buf[top - 1] : 0;
                int mismatch = (top == 0) || (t != '(');
                if (ok) ok = ok && !mismatch;
                if (!mismatch) {
                    --top;
                }
            }
            continue;
        } else if (c0 == (unsigned char)']') {
            vbool8_t m_rb = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)']', vl);
            vbool8_t m_not_rb = __riscv_vmnot_m_b8(m_rb, vl);
            long first_not = __riscv_vfirst_m_b8(m_not_rb, vl);
            size_t run = (first_not < 0) ? vl : (size_t)first_not;

            if (run > 0 && top >= (int)run) {
                vuint8m1_t vs = __riscv_vle8_v_u8m1((const unsigned char *)stack_buf + (size_t)(top - (int)run), run);
                vbool8_t m_match = __riscv_vmseq_vx_u8m1_b8(vs, (unsigned char)'[', run);
                size_t cnt = __riscv_vcpop_m_b8(m_match, run);
                if (cnt == run) {
                    top -= (int)run;
                    i += (int)run;
                    continue;
                }
            }

            for (size_t k = 0; k < run && i < n; ++k, ++i) {
                char t = (top > 0) ? stack_buf[top - 1] : 0;
                int mismatch = (top == 0) || (t != '[');
                if (ok) ok = ok && !mismatch;
                if (!mismatch) {
                    --top;
                }
            }
            continue;
        } else {
            vbool8_t m_lp = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)'(', vl);
            vbool8_t m_lb = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)'[', vl);
            vbool8_t m_open = __riscv_vmor_mm_b8(m_lp, m_lb, vl);
            vbool8_t m_rp = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)')', vl);
            vbool8_t m_rb = __riscv_vmseq_vx_u8m1_b8(va, (unsigned char)']', vl);
            vbool8_t m_close = __riscv_vmor_mm_b8(m_rp, m_rb, vl);
            vbool8_t m_any = __riscv_vmor_mm_b8(m_open, m_close, vl);
            vbool8_t m_other = __riscv_vmnot_m_b8(m_any, vl);

            vbool8_t m_not_other = __riscv_vmnot_m_b8(m_other, vl);
            long first_not = __riscv_vfirst_m_b8(m_not_other, vl);
            size_t run = (first_not < 0) ? vl : (size_t)first_not;

            if (run > 0) {
                if (top >= (int)run) {
                    top -= (int)run;
                } else {
                    if (ok) ok = 0;
                    top = 0;
                }
                i += (int)run;
                continue;
            }
        }

        {
            char c = a[i];
            if (c == '(' || c == '[') {
                stack_buf[top++] = c;
            } else {
                char t = (top > 0) ? stack_buf[top - 1] : 0;
                int mismatch = (top == 0) || (c == ')' && t != '(') || (c == ']' && t != '[');
                ok = ok && !mismatch;
                if (!mismatch) {
                    --top;
                }
            }
            ++i;
        }
    }

    return ok && (top == 0);
}
