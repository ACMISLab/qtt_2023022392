/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2868
 * Dataset record id: teacher::codenet_698bf19f6b652be5_variant_a::grounded_direct_v1
 * sample_id: codenet_698bf19f6b652be5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int parse_strided_ints_reduce(const char *text, int text_len, int *out, int max_count, int stride, int *alt_sum)
{
    if (!text || !out || max_count <= 0 || stride <= 0) {
        if (alt_sum) {
            *alt_sum = 0;
        }
        return 0;
    }

    int count = 0;
    int value = 0;
    int sign = 1;
    int has_digit = 0;
    int reduce = 0;

    for (int i = 0; i <= text_len && count < max_count; ++i) {
        char c = (i < text_len) ? text[i] : ' ';
        if (c >= '0' && c <= '9') {
            value = value * 10 + (c - '0');
            has_digit = 1;
        } else if (c == '-' && !has_digit) {
            sign = -1;
        } else {
            if (has_digit) {
                int parsed = sign * value;
                out[count * stride] = parsed;
                if ((parsed & 1) == 0) {
                    reduce += parsed;
                } else {
                    reduce -= parsed;
                }
                ++count;
                value = 0;
                sign = 1;
                has_digit = 0;
            } else {
                sign = 1;
            }
        }
    }

    if (alt_sum) {
        *alt_sum = reduce;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_strided_ints_reduce(const char *text, int text_len, int *out, int max_count, int stride, int *alt_sum)
{
    if (!text || !out || max_count <= 0 || stride <= 0) {
        if (alt_sum) {
            *alt_sum = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)max_count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    int32_t buf[vlmax];
    int buf_fill = 0;
    int out_index = 0;

    int value = 0;
    int sign = 1;
    int has_digit = 0;

    for (int i = 0; i <= text_len && out_index < max_count; ++i) {
        char c = (i < text_len) ? text[i] : ' ';
        if (c >= '0' && c <= '9') {
            value = value * 10 + (c - '0');
            has_digit = 1;
        } else if (c == '-' && !has_digit) {
            sign = -1;
        } else {
            if (has_digit) {
                buf[buf_fill++] = (int32_t)(sign * value);
                value = 0;
                sign = 1;
                has_digit = 0;

                if (buf_fill == (int)vlmax || out_index + buf_fill == max_count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)buf_fill);
                    vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);

                    ptrdiff_t base = (ptrdiff_t)out_index * (ptrdiff_t)stride;
                    __riscv_vsse32_v_i32m1((int32_t *)(out + base), byte_stride, v, vl);

                    const vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
                    const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);
                    const vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
                    const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(v, vneg, m_odd, vl);
                    vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, contrib, vl);

                    out_index += buf_fill;
                    buf_fill = 0;
                }
            } else {
                sign = 1;
            }
        }
    }

    if (buf_fill != 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)buf_fill);
        vint32m1_t v = __riscv_vle32_v_i32m1(buf, vl);

        ptrdiff_t base = (ptrdiff_t)out_index * (ptrdiff_t)stride;
        __riscv_vsse32_v_i32m1((int32_t *)(out + base), byte_stride, v, vl);

        const vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        const vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);
        const vint32m1_t vneg = __riscv_vneg_v_i32m1(v, vl);
        const vint32m1_t contrib = __riscv_vmerge_vvm_i32m1(v, vneg, m_odd, vl);
        vacc = __riscv_vadd_vv_i32m1_tu(vacc, vacc, contrib, vl);

        out_index += buf_fill;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t redv = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int32_t reduce = 0;
    __riscv_vse32_v_i32m1(&reduce, redv, 1);

    if (alt_sum) {
        *alt_sum = reduce;
    }
    return out_index;
}
