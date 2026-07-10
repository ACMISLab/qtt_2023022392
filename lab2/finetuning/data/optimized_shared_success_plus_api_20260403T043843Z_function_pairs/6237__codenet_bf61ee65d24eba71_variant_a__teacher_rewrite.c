/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6237
 * Dataset record id: teacher::codenet_bf61ee65d24eba71_variant_a::whitelist_strict_v1
 * sample_id: codenet_bf61ee65d24eba71_variant_a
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
int parse_scaled_series(const char *text, int count, int record_width, int out_stride, int scale_digits, int *out, long long *sum_out)
{
    if (text == 0 || out == 0 || count < 0 || record_width <= 0 || out_stride <= 0 || scale_digits < 0) {
        return -1;
    }

    long long reduction = 0;

    for (int i = 0; i < count; ++i) {
        const char *row = text + i * record_width;
        long long value = 0;
        int sign = 1;
        int seen_dot = 0;
        int frac_digits = 0;
        int has_digit = 0;

        for (int j = 0; j < record_width; ++j) {
            char c = row[j];

            if (c == '\0' || c == ',' || c == ';' || c == ' ' || c == '\n' || c == '\t') {
                break;
            }
            if (c == '-' && !has_digit && !seen_dot) {
                sign = -1;
                continue;
            }
            if (c == '+' && !has_digit && !seen_dot) {
                continue;
            }
            if (c == '.') {
                if (seen_dot) {
                    return -2;
                }
                seen_dot = 1;
                continue;
            }
            if (c < '0' || c > '9') {
                return -3;
            }

            has_digit = 1;
            value = value * 10 + (long long)(c - '0');
            if (seen_dot) {
                ++frac_digits;
            }
        }

        if (!has_digit) {
            return -4;
        }

        while (frac_digits < scale_digits) {
            value *= 10;
            ++frac_digits;
        }
        while (frac_digits > scale_digits) {
            value = (value + 5) / 10;
            --frac_digits;
        }

        long long scaled = sign * value;
        if (scaled > 2147483647LL) {
            scaled = 2147483647LL;
        } else if (scaled < -2147483648LL) {
            scaled = -2147483648LL;
        }

        int idx = i * out_stride;
        out[idx] = (int)scaled;

        if ((i & 1) == 0) {
            reduction += scaled;
        } else if (scaled > 0) {
            reduction += scaled / 2;
        } else {
            reduction -= scaled;
        }
    }

    if (sum_out != 0) {
        *sum_out = reduction;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_scaled_series(const char *text, int count, int record_width, int out_stride, int scale_digits, int *out, long long *sum_out)
{
    if (text == 0 || out == 0 || count < 0 || record_width <= 0 || out_stride <= 0 || scale_digits < 0) {
        return -1;
    }

    long long reduction = 0;
    if (count == 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        return 0;
    }

    long long contrib[count];

    for (int i = 0; i < count; ++i) {
        const char *row = text + i * record_width;
        long long value = 0;
        int sign = 1;
        int seen_dot = 0;
        int frac_digits = 0;
        int has_digit = 0;

        for (int j = 0; j < record_width; ++j) {
            char c = row[j];

            if (c == '\0' || c == ',' || c == ';' || c == ' ' || c == '\n' || c == '\t') {
                break;
            }
            if (c == '-' && !has_digit && !seen_dot) {
                sign = -1;
                continue;
            }
            if (c == '+' && !has_digit && !seen_dot) {
                continue;
            }
            if (c == '.') {
                if (seen_dot) {
                    return -2;
                }
                seen_dot = 1;
                continue;
            }
            if (c < '0' || c > '9') {
                return -3;
            }

            has_digit = 1;
            value = value * 10 + (long long)(c - '0');
            if (seen_dot) {
                ++frac_digits;
            }
        }

        if (!has_digit) {
            return -4;
        }

        while (frac_digits < scale_digits) {
            value *= 10;
            ++frac_digits;
        }
        while (frac_digits > scale_digits) {
            value = (value + 5) / 10;
            --frac_digits;
        }

        long long scaled = sign * value;
        if (scaled > 2147483647LL) {
            scaled = 2147483647LL;
        } else if (scaled < -2147483648LL) {
            scaled = -2147483648LL;
        }

        out[i * out_stride] = (int)scaled;

        if ((i & 1) == 0) {
            contrib[i] = scaled;
        } else if (scaled > 0) {
            contrib[i] = scaled / 2;
        } else {
            contrib[i] = -scaled;
        }
    }

    size_t rem = (size_t)count;
    const int64_t *ptr = (const int64_t *)contrib;
    size_t vl_acc = __riscv_vsetvl_e64m1(rem);
    vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vl_acc);

    while (rem >= vl_acc) {
        vint64m1_t v = __riscv_vle64_v_i64m1(ptr, vl_acc);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl_acc);
        ptr += vl_acc;
        rem -= vl_acc;
    }

    if (rem) {
        size_t vl = __riscv_vsetvl_e64m1(rem);
        vint64m1_t v = __riscv_vle64_v_i64m1(ptr, vl);
        vacc = __riscv_vadd_vv_i64m1(vacc, v, vl);
    }

    vint64m1_t v0 = __riscv_vmv_v_x_i64m1(0, vl_acc);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m1_i64m1(vacc, v0, vl_acc);
    __riscv_vse64_v_i64m1((int64_t *)&reduction, vsum, 1);

    if (sum_out != 0) {
        *sum_out = reduction;
    }
    return 0;
}
