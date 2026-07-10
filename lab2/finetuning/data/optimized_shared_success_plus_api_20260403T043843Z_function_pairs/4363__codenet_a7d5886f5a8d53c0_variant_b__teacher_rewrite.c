/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4363
 * Dataset record id: teacher::codenet_a7d5886f5a8d53c0_variant_b::grounded_direct_v1
 * sample_id: codenet_a7d5886f5a8d53c0_variant_b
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
int parse_text_grid_with_neighborhood_sum(const char *text, int length, int rows, int cols, int *out, int out_stride)
{
    if (text == 0 || out == 0 || length < 0 || rows <= 0 || cols <= 0 || out_stride < cols) {
        return -1;
    }

    int parsed[rows][cols];
    int pos = 0;
    int parsed_count = 0;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            while (pos < length) {
                char ch = text[pos];
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+') {
                    break;
                }
                pos++;
            }

            if (pos >= length) {
                parsed[r][c] = 0;
                continue;
            }

            int minus_flag = 0;
            if (text[pos] == '-' || text[pos] == '+') {
                minus_flag = (text[pos] == '-');
                pos++;
            }

            int counter = 0;
            int overflowed = 0;
            long long value = 0;

            while (pos < length) {
                char ch = text[pos];
                if (ch < '0' || ch > '9') {
                    break;
                }

                if (counter > 10) {
                    overflowed = 1;
                    value = minus_flag ? (-2147483647LL - 1LL) : 2147483647LL;
                    while (pos < length && text[pos] >= '0' && text[pos] <= '9') {
                        pos++;
                    }
                    break;
                }

                if (counter == 0 && ch == '0') {
                    pos++;
                    continue;
                }

                value = value * 10 + (long long)(ch - '0');
                counter++;
                pos++;
            }

            if (!overflowed && minus_flag) {
                value = -value;
            }

            if (value > 2147483647LL) {
                value = 2147483647LL;
            } else if (value < (-2147483647LL - 1LL)) {
                value = -2147483647LL - 1LL;
            }

            parsed[r][c] = (int)value;
            parsed_count++;
        }
    }

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            long long sum = 0;

            for (int dr = -1; dr <= 1; dr++) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; dc++) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)parsed[rr][cc];
                }
            }

            if (sum > 2147483647LL) {
                sum = 2147483647LL;
            } else if (sum < (-2147483647LL - 1LL)) {
                sum = -2147483647LL - 1LL;
            }

            out[r * out_stride + c] = (int)sum;
        }
    }

    return parsed_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int parse_text_grid_with_neighborhood_sum(const char *text, int length, int rows, int cols, int *out, int out_stride)
{
    if (text == 0 || out == 0 || length < 0 || rows <= 0 || cols <= 0 || out_stride < cols) {
        return -1;
    }

    int parsed[rows * cols];
    int pos = 0;
    int parsed_count = 0;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < cols; c++) {
            while (pos < length) {
                char ch = text[pos];
                if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+') {
                    break;
                }
                pos++;
            }

            if (pos >= length) {
                parsed[r * cols + c] = 0;
                continue;
            }

            int minus_flag = 0;
            if (text[pos] == '-' || text[pos] == '+') {
                minus_flag = (text[pos] == '-');
                pos++;
            }

            int counter = 0;
            int overflowed = 0;
            long long value = 0;

            while (pos < length) {
                char ch = text[pos];
                if (ch < '0' || ch > '9') {
                    break;
                }

                if (counter > 10) {
                    overflowed = 1;
                    value = minus_flag ? (-2147483647LL - 1LL) : 2147483647LL;
                    while (pos < length && text[pos] >= '0' && text[pos] <= '9') {
                        pos++;
                    }
                    break;
                }

                if (counter == 0 && ch == '0') {
                    pos++;
                    continue;
                }

                value = value * 10 + (long long)(ch - '0');
                counter++;
                pos++;
            }

            if (!overflowed && minus_flag) {
                value = -value;
            }

            if (value > 2147483647LL) {
                value = 2147483647LL;
            } else if (value < (-2147483647LL - 1LL)) {
                value = -2147483647LL - 1LL;
            }

            parsed[r * cols + c] = (int)value;
            parsed_count++;
        }
    }

    const int safe_bound = 238609294;

    for (int r = 0; r < rows; r++) {
        int *out_row = out + r * out_stride;

        if (r == 0 || r == rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; c++) {
                long long sum = 0;
                for (int dr = -1; dr <= 1; dr++) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; dc++) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        sum += (long long)parsed[rr * cols + cc];
                    }
                }

                if (sum > 2147483647LL) {
                    sum = 2147483647LL;
                } else if (sum < (-2147483647LL - 1LL)) {
                    sum = -2147483647LL - 1LL;
                }
                out_row[c] = (int)sum;
            }
            continue;
        }

        const int32_t *row_prev = (const int32_t *)(parsed + (r - 1) * cols);
        const int32_t *row_curr = (const int32_t *)(parsed + r * cols);
        const int32_t *row_next = (const int32_t *)(parsed + (r + 1) * cols);

        {
            long long sum = 0;
            int c = 0;
            for (int dr = -1; dr <= 1; dr++) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; dc++) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)parsed[rr * cols + cc];
                }
            }
            if (sum > 2147483647LL) {
                sum = 2147483647LL;
            } else if (sum < (-2147483647LL - 1LL)) {
                sum = -2147483647LL - 1LL;
            }
            out_row[0] = (int)sum;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            int safe = 1;
            int left = c - 1;
            int right = c + (int)vl;
            for (int cc = left; cc <= right; cc++) {
                int v0 = row_prev[cc];
                int v1 = row_curr[cc];
                int v2 = row_next[cc];
                if (v0 > safe_bound || v0 < -safe_bound || v1 > safe_bound || v1 < -safe_bound || v2 > safe_bound || v2 < -safe_bound) {
                    safe = 0;
                    break;
                }
            }

            if (safe) {
                const int32_t *top = row_prev + c;
                const int32_t *mid = row_curr + c;
                const int32_t *bot = row_next + c;

                vint32m1_t t0 = __riscv_vle32_v_i32m1(top - 1, vl);
                vint32m1_t t1 = __riscv_vle32_v_i32m1(top, vl);
                vint32m1_t t2 = __riscv_vle32_v_i32m1(top + 1, vl);

                vint32m1_t m0 = __riscv_vle32_v_i32m1(mid - 1, vl);
                vint32m1_t m1 = __riscv_vle32_v_i32m1(mid, vl);
                vint32m1_t m2 = __riscv_vle32_v_i32m1(mid + 1, vl);

                vint32m1_t b0 = __riscv_vle32_v_i32m1(bot - 1, vl);
                vint32m1_t b1 = __riscv_vle32_v_i32m1(bot, vl);
                vint32m1_t b2 = __riscv_vle32_v_i32m1(bot + 1, vl);

                vint32m1_t s = __riscv_vadd_vv_i32m1(t0, t1, vl);
                s = __riscv_vadd_vv_i32m1(s, t2, vl);
                s = __riscv_vadd_vv_i32m1(s, m0, vl);
                s = __riscv_vadd_vv_i32m1(s, m1, vl);
                s = __riscv_vadd_vv_i32m1(s, m2, vl);
                s = __riscv_vadd_vv_i32m1(s, b0, vl);
                s = __riscv_vadd_vv_i32m1(s, b1, vl);
                s = __riscv_vadd_vv_i32m1(s, b2, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), s, vl);
            } else {
                for (size_t i = 0; i < vl; i++) {
                    int cc = c + (int)i;
                    long long sum = 0;
                    sum += (long long)row_prev[cc - 1];
                    sum += (long long)row_prev[cc];
                    sum += (long long)row_prev[cc + 1];
                    sum += (long long)row_curr[cc - 1];
                    sum += (long long)row_curr[cc];
                    sum += (long long)row_curr[cc + 1];
                    sum += (long long)row_next[cc - 1];
                    sum += (long long)row_next[cc];
                    sum += (long long)row_next[cc + 1];

                    if (sum > 2147483647LL) {
                        sum = 2147483647LL;
                    } else if (sum < (-2147483647LL - 1LL)) {
                        sum = -2147483647LL - 1LL;
                    }
                    out_row[cc] = (int)sum;
                }
            }

            c += (int)vl;
        }

        {
            long long sum = 0;
            int c_last = cols - 1;
            for (int dr = -1; dr <= 1; dr++) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; dc++) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    sum += (long long)parsed[rr * cols + cc];
                }
            }
            if (sum > 2147483647LL) {
                sum = 2147483647LL;
            } else if (sum < (-2147483647LL - 1LL)) {
                sum = -2147483647LL - 1LL;
            }
            out_row[c_last] = (int)sum;
        }
    }

    return parsed_count;
}
