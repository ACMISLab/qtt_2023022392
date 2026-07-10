/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5190
 * Dataset record id: teacher::codenet_cda39d1a1946f461_variant_b::grounded_direct_v1
 * sample_id: codenet_cda39d1a1946f461_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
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
void build_signed_row_window_integral(
    const char *digit_matrix,
    const unsigned char *minus_mask,
    int rows,
    int cols,
    int digit_stride,
    int mask_stride,
    int window,
    int *out,
    int out_stride)
{
    if (digit_matrix == 0 || minus_mask == 0 || out == 0 || rows <= 0 || cols <= 0 || window <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            if (c + window <= cols) {
                int i = 0;
                int counter = window;
                long long value = 0;

                while (counter > 0) {
                    char ch = digit_matrix[r * digit_stride + (c + i)];
                    int digit = (ch >= '0' && ch <= '9') ? (ch - '0') : 0;
                    value = value * 10 + (long long)digit;
                    i++;
                    counter--;
                }

                if (minus_mask[r * mask_stride + c] != 0) {
                    value = -value;
                }

                long long acc = value;
                if (r > 0) {
                    acc += (long long)out[(r - 1) * out_stride + c];
                }
                if (c > 0) {
                    acc += (long long)out[r * out_stride + (c - 1)];
                }
                if (r > 0 && c > 0) {
                    acc -= (long long)out[(r - 1) * out_stride + (c - 1)];
                }

                if (acc > 2147483647LL) {
                    acc = 2147483647LL;
                } else if (acc < -2147483648LL) {
                    acc = -2147483648LL;
                }

                out[r * out_stride + c] = (int)acc;
            } else {
                out[r * out_stride + c] = 0;
            }
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_signed_row_window_integral(const char *digit_matrix, const unsigned char *minus_mask, int rows, int cols, int digit_stride, int mask_stride, int window, int *out, int out_stride)
{
    if (digit_matrix == 0 || minus_mask == 0 || out == 0 || rows <= 0 || cols <= 0 || window <= 0) {
        return;
    }

    int valid_cols = cols - window + 1;
    if (valid_cols < 0) {
        valid_cols = 0;
    }

    for (int r = 0; r < rows; ++r) {
        const char *digit_row = digit_matrix + r * digit_stride;
        const unsigned char *mask_row = minus_mask + r * mask_stride;
        int *out_row = out + r * out_stride;
        const int *prev_row = (r > 0) ? (out + (r - 1) * out_stride) : 0;

        long long pow10 = 1;
        for (int k = 1; k < window; ++k) {
            pow10 *= 10;
        }

        long long rolling_value = 0;
        if (valid_cols > 0) {
            for (int k = 0; k < window; ++k) {
                char ch = digit_row[k];
                int digit = (ch >= '0' && ch <= '9') ? (ch - '0') : 0;
                rolling_value = rolling_value * 10 + (long long)digit;
            }

            for (int c = 0; c < valid_cols; ++c) {
                if (c > 0) {
                    char ch_out = digit_row[c - 1];
                    int out_digit = (ch_out >= '0' && ch_out <= '9') ? (ch_out - '0') : 0;
                    char ch_in = digit_row[c + window - 1];
                    int in_digit = (ch_in >= '0' && ch_in <= '9') ? (ch_in - '0') : 0;
                    rolling_value = (rolling_value - (long long)out_digit * pow10) * 10 + (long long)in_digit;
                }

                long long value = (mask_row[c] != 0) ? -rolling_value : rolling_value;

                long long acc = value;
                if (r > 0) {
                    acc += (long long)prev_row[c];
                }
                if (c > 0) {
                    acc += (long long)out_row[c - 1];
                }
                if (r > 0 && c > 0) {
                    acc -= (long long)prev_row[c - 1];
                }

                if (acc > 2147483647LL) {
                    acc = 2147483647LL;
                } else if (acc < -2147483648LL) {
                    acc = -2147483648LL;
                }
                out_row[c] = (int)acc;
            }
        }

        for (int c = valid_cols; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vzero, vl);
            c += (int)vl;
        }
    }
}
