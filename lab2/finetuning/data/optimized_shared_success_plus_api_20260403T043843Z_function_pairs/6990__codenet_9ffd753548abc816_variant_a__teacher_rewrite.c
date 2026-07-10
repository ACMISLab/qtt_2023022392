/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6990
 * Dataset record id: teacher::codenet_9ffd753548abc816_variant_a::grounded_direct_v1
 * sample_id: codenet_9ffd753548abc816_variant_a
 * split: val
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
int parse_signed_stride_reduce(const char *text, int text_len, int *out, int out_len, int stride, int clamp_min, int clamp_max, long long *reduction) {
    if (reduction) {
        *reduction = 0;
    }
    if (!text || !out || text_len <= 0 || out_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp_min > clamp_max) {
        int tmp = clamp_min;
        clamp_min = clamp_max;
        clamp_max = tmp;
    }

    int i = 0;
    int written = 0;
    long long acc = 0;

    while (i < text_len && written < out_len) {
        int sign = 1;

        while (i < text_len) {
            char c = text[i];
            if (c == '-' && i + 1 < text_len && text[i + 1] >= '0' && text[i + 1] <= '9') {
                sign = -1;
                i++;
                break;
            }
            if (c == '+' && i + 1 < text_len && text[i + 1] >= '0' && text[i + 1] <= '9') {
                i++;
                break;
            }
            if (c >= '0' && c <= '9') {
                break;
            }
            i++;
        }

        if (i >= text_len) {
            break;
        }
        if (text[i] < '0' || text[i] > '9') {
            continue;
        }

        int value = 0;
        for (; i < text_len; ++i) {
            char c = text[i];
            if (c < '0' || c > '9') {
                break;
            }
            int d = c - '0';
            if (value > 214748364) {
                value = 214748364;
            } else {
                value = value * 10 + d;
            }
        }

        value *= sign;
        if (value < clamp_min) {
            value = clamp_min;
        } else if (value > clamp_max) {
            value = clamp_max;
        }

        out[written * stride] = value;

        if ((written & 1) == 0) {
            if (value >= 0) {
                acc += (long long)value;
            }
        } else {
            if (value < 0) {
                acc += -(long long)value;
            }
        }

        written++;
    }

    for (int k = written; k < out_len; ++k) {
        out[k * stride] = 0;
    }

    if (reduction) {
        *reduction = acc;
    }
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_signed_stride_reduce(const char *text, int text_len, int *out, int out_len, int stride, int clamp_min, int clamp_max, long long *reduction)
{
    if (reduction) {
        *reduction = 0;
    }
    if (!text || !out || text_len <= 0 || out_len <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (clamp_min > clamp_max) {
        int tmp = clamp_min;
        clamp_min = clamp_max;
        clamp_max = tmp;
    }

    int i = 0;
    int written = 0;
    long long acc = 0;

    while (i < text_len && written < out_len) {
        int sign = 1;

        while (i < text_len) {
            char c = text[i];
            if (c == '-' && i + 1 < text_len && text[i + 1] >= '0' && text[i + 1] <= '9') {
                sign = -1;
                i++;
                break;
            }
            if (c == '+' && i + 1 < text_len && text[i + 1] >= '0' && text[i + 1] <= '9') {
                i++;
                break;
            }
            if (c >= '0' && c <= '9') {
                break;
            }
            i++;
        }

        if (i >= text_len) {
            break;
        }
        if (text[i] < '0' || text[i] > '9') {
            continue;
        }

        int value = 0;
        for (; i < text_len; ++i) {
            char c = text[i];
            if (c < '0' || c > '9') {
                break;
            }
            int d = c - '0';
            if (value > 214748364) {
                value = 214748364;
            } else {
                value = value * 10 + d;
            }
        }

        value *= sign;
        if (value < clamp_min) {
            value = clamp_min;
        } else if (value > clamp_max) {
            value = clamp_max;
        }

        out[written * stride] = value;

        if ((written & 1) == 0) {
            if (value >= 0) {
                acc += (long long)value;
            }
        } else {
            if (value < 0) {
                acc += -(long long)value;
            }
        }

        written++;
    }

    if (written < out_len) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int idx = written;
        while (idx < out_len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(out_len - idx));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(out + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, z, vl);
            idx += (int)vl;
        }
    }

    if (reduction) {
        *reduction = acc;
    }
    return written;
}
