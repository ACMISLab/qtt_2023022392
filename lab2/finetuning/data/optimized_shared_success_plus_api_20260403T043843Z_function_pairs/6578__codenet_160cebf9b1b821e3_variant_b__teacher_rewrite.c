/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6578
 * Dataset record id: teacher::codenet_160cebf9b1b821e3_variant_b::typed_lane_retry_v1
 * sample_id: codenet_160cebf9b1b821e3_variant_b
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
void compute_span_block_average(const int *matrix, int rows, int cols, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int prev_greater[cols];
        int top = -1;
        int c = 0;

        while (c < cols) {
            int idx = r * cols + c;
            int value = matrix[idx];

            while (top != -1 && matrix[r * cols + top] <= value) {
                top = prev_greater[top];
            }

            prev_greater[c] = top;
            int left = top + 1;
            top = c;

            int sum = 0;
            int count = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = left;
                    while (cc <= c) {
                        sum += matrix[rr * cols + cc];
                        count++;
                        cc++;
                    }
                }
                rr++;
            }

            out[idx] = (count > 0) ? (sum / count) : 0;
            c++;
        }

        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_span_block_average(const int *matrix, int rows, int cols, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; r++) {
        int prev_greater[cols];
        int top = -1;

        const int row_base = r * cols;
        for (int c = 0; c < cols; c++) {
            const int idx = row_base + c;
            const int value = matrix[idx];

            while (top != -1 && matrix[row_base + top] <= value) {
                top = prev_greater[top];
            }

            prev_greater[c] = top;
            const int left = top + 1;
            top = c;

            const int len = c - left + 1;
            if (len <= 0) {
                out[idx] = 0;
                continue;
            }

            const int has_r0 = (r - 1 >= 0);
            const int has_r2 = (r + 1 < rows);
            const int valid_rows = has_r0 + 1 + has_r2;

            const int *p0 = has_r0 ? (matrix + (r - 1) * cols + left) : (const int *)0;
            const int *p1 = matrix + r * cols + left;
            const int *p2 = has_r2 ? (matrix + (r + 1) * cols + left) : (const int *)0;

            size_t vl0 = __riscv_vsetvl_e32m1((size_t)len);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl0);

            int remaining = len;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                if (p0) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(p0, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    p0 += vl;
                }
                {
                    vint32m1_t v = __riscv_vle32_v_i32m1(p1, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    p1 += vl;
                }
                if (p2) {
                    vint32m1_t v = __riscv_vle32_v_i32m1(p2, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    p2 += vl;
                }

                remaining -= (int)vl;
            }

            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl0);
            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, zero, vl0);
            int sum = 0;
            __riscv_vse32_v_i32m1(&sum, red, 1);

            const int count = valid_rows * len;
            out[idx] = sum / count;
        }
    }
}
