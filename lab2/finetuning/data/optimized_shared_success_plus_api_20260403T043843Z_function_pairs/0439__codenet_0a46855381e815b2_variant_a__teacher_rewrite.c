/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0439
 * Dataset record id: teacher::codenet_0a46855381e815b2_variant_a::grounded_direct_v1
 * sample_id: codenet_0a46855381e815b2_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int reduce_strided_parenthesis_stream(const int *data, const char *tokens, int n, int stride,
                                      int *stack_buf, int stack_cap,
                                      int *segment_out, int segment_cap)
{
    int i = 0;
    int top = -1;
    int acc = 0;
    int produced = 0;

    if (!data || !tokens || !stack_buf || n < 0 || stride <= 0 || stack_cap <= 0 || segment_cap < 0) {
        return -1;
    }
    if (segment_cap > 0 && !segment_out) {
        return -1;
    }

    while (i < n) {
        char t = tokens[i];
        if (t == '(') {
            if (top + 1 >= stack_cap) {
                return -2;
            }
            stack_buf[++top] = acc;
            acc = 0;
        } else if (t == ')') {
            int parent;
            int inner;
            if (top < 0) {
                return -3;
            }
            inner = acc;
            if (produced < segment_cap) {
                segment_out[produced] = inner;
            }
            produced++;

            parent = stack_buf[top--];
            if (inner >= parent) {
                acc = inner + parent;
            } else {
                acc = parent - inner;
            }
        } else {
            int v = data[i * stride];
            if (v >= 0) {
                acc += v;
            } else {
                acc -= v;
            }

            if ((i & 1) != 0 && v > 0) {
                acc -= v / 2;
            }
        }
        i++;
    }

    while (top >= 0) {
        int parent = stack_buf[top--];
        if (acc >= parent) {
            acc += parent;
        } else {
            acc = parent - acc;
        }
    }

    if (produced < segment_cap) {
        segment_out[produced] = acc;
    }
    produced++;

    return produced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_parenthesis_stream(const int *data, const char *tokens, int n, int stride, int *stack_buf, int stack_cap, int *segment_out, int segment_cap)
{
    int i = 0;
    int top = -1;
    int acc = 0;
    int produced = 0;
    ptrdiff_t byte_stride;

    if (!data || !tokens || !stack_buf || n < 0 || stride <= 0 || stack_cap <= 0 || segment_cap < 0) {
        return -1;
    }
    if (segment_cap > 0 && !segment_out) {
        return -1;
    }

    byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < n) {
        char t = tokens[i];
        if (t == '(') {
            if (top + 1 >= stack_cap) {
                return -2;
            }
            stack_buf[++top] = acc;
            acc = 0;
            i++;
        } else if (t == ')') {
            int parent;
            int inner;
            if (top < 0) {
                return -3;
            }
            inner = acc;
            if (produced < segment_cap) {
                segment_out[produced] = inner;
            }
            produced++;

            parent = stack_buf[top--];
            if (inner >= parent) {
                acc = inner + parent;
            } else {
                acc = parent - inner;
            }
            i++;
        } else {
            int run_end = i;
            while (run_end < n) {
                char rt = tokens[run_end];
                if (rt == '(' || rt == ')') {
                    break;
                }
                run_end++;
            }

            {
                int count = run_end - i;
                int processed = 0;

                while (processed < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - processed));
                    vint32m1_t vs = __riscv_vlse32_v_i32m1(data + (ptrdiff_t)(i + processed) * (ptrdiff_t)stride, byte_stride, vl);

                    vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
                    vint32m1_t v_abs = __riscv_vmerge_vvm_i32m1(vs, __riscv_vneg_v_i32m1(vs, vl), m_neg, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vid = __riscv_vadd_vx_u32m1(vid, (uint32_t)(i + processed), vl);
                    vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(vid, 1u, vl), 0u, vl);
                    vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
                    vbool32_t m_half = __riscv_vmand_mm_b32(m_odd, m_pos, vl);

                    vint32m1_t v_half = __riscv_vsra_vx_i32m1(vs, 1, vl);
                    vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t v_sub = __riscv_vmerge_vvm_i32m1(v_zero, v_half, m_half, vl);
                    vint32m1_t v_contrib = __riscv_vsub_vv_i32m1(v_abs, v_sub, vl);

                    vint32m1_t v_sum = __riscv_vredsum_vs_i32m1_i32m1(v_contrib, v_zero, vl);
                    acc += __riscv_vmv_x_s_i32m1_i32(v_sum);

                    processed += (int)vl;
                }
            }

            i = run_end;
        }
    }

    while (top >= 0) {
        int parent = stack_buf[top--];
        if (acc >= parent) {
            acc += parent;
        } else {
            acc = parent - acc;
        }
    }

    if (produced < segment_cap) {
        segment_out[produced] = acc;
    }
    produced++;

    return produced;
}
