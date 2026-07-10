/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5113
 * Dataset record id: teacher::codenet_c8ce5da83e4a62f1_variant_a::grounded_direct_v1
 * sample_id: codenet_c8ce5da83e4a62f1_variant_a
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
int parse_strided_numbers_and_reduce(const char *src, int count, int stride, int *out, int out_cap) {
    if (src == 0 || out == 0 || count <= 0 || out_cap <= 0 || stride <= 0) {
        return 0;
    }

    int produced = 0;
    int idx = 0;

    for (; idx < count && produced < out_cap; ) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        for (; idx < count; ++idx) {
            char c = *(src + idx * stride);
            if (c >= '0' && c <= '9') {
                break;
            }
            if (c == '-') {
                sign = -1;
            } else if (c == '+') {
                sign = 1;
            }
        }

        for (; idx < count; ++idx) {
            char c = *(src + idx * stride);
            if (c < '0' || c > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (c - '0');
            has_digit = 1;
        }

        if (!has_digit) {
            break;
        }

        out[produced] = value * sign;
        produced++;
    }

    int reduced = 0;
    for (idx = 0; idx < produced; ++idx) {
        if (idx > 0 && out[idx] < out[idx - 1]) {
            out[idx] += (out[idx - 1] - out[idx]) / 2;
        }
        reduced += out[idx];
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_strided_numbers_and_reduce(const char *src, int count, int stride, int *out, int out_cap)
{
    if (src == 0 || out == 0 || count <= 0 || out_cap <= 0 || stride <= 0) {
        return 0;
    }

    int produced = 0;
    int idx = 0;

    for (; idx < count && produced < out_cap; ) {
        int sign = 1;
        int value = 0;
        int has_digit = 0;

        for (; idx < count; ++idx) {
            char c = *(src + idx * stride);
            if (c >= '0' && c <= '9') {
                break;
            }
            if (c == '-') {
                sign = -1;
            } else if (c == '+') {
                sign = 1;
            }
        }

        for (; idx < count; ++idx) {
            char c = *(src + idx * stride);
            if (c < '0' || c > '9') {
                break;
            }
            value = (value << 3) + (value << 1) + (c - '0');
            has_digit = 1;
        }

        if (!has_digit) {
            break;
        }

        out[produced] = value * sign;
        produced++;
    }

    for (idx = 0; idx < produced; ++idx) {
        if (idx > 0 && out[idx] < out[idx - 1]) {
            out[idx] += (out[idx - 1] - out[idx]) / 2;
        }
    }

    if (produced <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)produced);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;

    idx = 0;
    while (idx < produced) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(produced - idx));
        vint32m1_t v = __riscv_vle32_v_i32m1(out + idx, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        idx += (int)vl;
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
