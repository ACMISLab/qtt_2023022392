/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1025
 * Dataset record id: teacher::codenet_246a5d5dd21a04dc_variant_a::grounded_direct_v1
 * sample_id: codenet_246a5d5dd21a04dc_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int decode_stride_numbers(const char *src, int n, int stride, int *out, int out_cap) {
    int sign = 1;
    int value = 0;
    int has_digit = 0;
    int produced = 0;
    int abs_sum = 0;

    if (src == 0 || out == 0 || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        char ch = *(src + i);

        if (ch == '-' && has_digit == 0) {
            sign = -1;
            continue;
        }

        if (ch >= '0' && ch <= '9') {
            if (has_digit) {
                value = value * 10 + (ch - '0');
            } else {
                value = ch - '0';
                has_digit = 1;
            }
            continue;
        }

        if (has_digit) {
            int v = sign * value;
            if (produced < out_cap) {
                *(out + produced) = v;
                abs_sum += (v >= 0) ? v : -v;
            }
            produced++;
        }

        sign = 1;
        value = 0;
        has_digit = 0;
    }

    if (has_digit) {
        int v = sign * value;
        if (produced < out_cap) {
            *(out + produced) = v;
            abs_sum += (v >= 0) ? v : -v;
        }
        produced++;
    }

    {
        int written = (produced < out_cap) ? produced : out_cap;
        for (int i = 1; i < written; i += 2) {
            if (*(out + i) > 0) {
                *(out + i) -= *(out + i - 1) / 3;
            }
        }
    }

    return abs_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int decode_stride_numbers(const char *src, int n, int stride, int *out, int out_cap)
{
    int sign = 1;
    int value = 0;
    int has_digit = 0;
    int produced = 0;
    int abs_sum = 0;

    if (src == 0 || out == 0 || n <= 0 || stride <= 0 || out_cap <= 0) {
        return 0;
    }

    for (int i = 0; i < n; i += stride) {
        char ch = *(src + i);

        if (ch == '-' && has_digit == 0) {
            sign = -1;
            continue;
        }

        if (ch >= '0' && ch <= '9') {
            if (has_digit) {
                value = value * 10 + (ch - '0');
            } else {
                value = ch - '0';
                has_digit = 1;
            }
            continue;
        }

        if (has_digit) {
            int v = sign * value;
            if (produced < out_cap) {
                *(out + produced) = v;
                abs_sum += (v >= 0) ? v : -v;
            }
            produced++;
        }

        sign = 1;
        value = 0;
        has_digit = 0;
    }

    if (has_digit) {
        int v = sign * value;
        if (produced < out_cap) {
            *(out + produced) = v;
            abs_sum += (v >= 0) ? v : -v;
        }
        produced++;
    }

    {
        int written = (produced < out_cap) ? produced : out_cap;
        int pair_count = written / 2;
        if (pair_count > 0) {
            ptrdiff_t byte_stride = (ptrdiff_t)(2 * (int)sizeof(int32_t));
            for (int j = 0; j < pair_count; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - j));
                vint32m1_t v_odd = __riscv_vlse32_v_i32m1((const int32_t *)(out + 1 + 2 * j), byte_stride, vl);
                vint32m1_t v_prev = __riscv_vlse32_v_i32m1((const int32_t *)(out + 2 * j), byte_stride, vl);

                vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v_odd, 0, vl);
                vint32m1_t v_div3 = __riscv_vdiv_vx_i32m1(v_prev, 3, vl);
                vint32m1_t v_sub = __riscv_vsub_vv_i32m1(v_odd, v_div3, vl);
                vint32m1_t v_out = __riscv_vmerge_vvm_i32m1(v_odd, v_sub, m_pos, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(out + 1 + 2 * j), byte_stride, v_out, vl);
                j += (int)vl;
            }
        }
    }

    return abs_sum;
}
