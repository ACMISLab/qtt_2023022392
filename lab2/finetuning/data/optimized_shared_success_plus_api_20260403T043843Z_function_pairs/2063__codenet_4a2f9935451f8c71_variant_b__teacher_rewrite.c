/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2063
 * Dataset record id: teacher::codenet_4a2f9935451f8c71_variant_b::grounded_direct_v1
 * sample_id: codenet_4a2f9935451f8c71_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void matrix_neighborhood_digit_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int i = 0;
    while (i < rows) {
        int j = 0;
        while (j < cols) {
            int r_begin = (i > 0) ? (i - 1) : i;
            int r_end = (i + 1 < rows) ? (i + 1) : i;
            int c_begin = (j > 0) ? (j - 1) : j;
            int c_end = (j + 1 < cols) ? (j + 1) : j;
            int rr = r_begin;
            int acc = 0;

            while (rr <= r_end) {
                int cc = c_begin;
                while (cc <= c_end) {
                    int raw = src[rr][cc];
                    unsigned int value;
                    int digits[16];
                    int stack_p = 0;

                    if (raw < 0) {
                        value = (unsigned int)(-(long long)raw);
                    } else {
                        value = (unsigned int)raw;
                    }

                    if (value == 0U) {
                        digits[stack_p++] = 0;
                    } else {
                        while (value != 0U && stack_p < 16) {
                            digits[stack_p++] = (int)(value % 10U);
                            value /= 10U;
                        }
                    }

                    while (stack_p > 0) {
                        acc += digits[--stack_p];
                    }

                    cc++;
                }
                rr++;
            }

            dst[i][j] = acc;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_digit_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int buf0[cols];
    int buf1[cols];
    int buf2[cols];
    int *buf_prev = buf0;
    int *buf_curr = buf1;
    int *buf_next = buf2;

    {
        int j = 0;
        while (j < cols) {
            int raw = src[0][j];
            unsigned int value = (raw < 0) ? (unsigned int)(-(long long)raw) : (unsigned int)raw;
            int sum = 0;
            while (value != 0U) {
                sum += (int)(value % 10U);
                value /= 10U;
            }
            buf_curr[j] = sum;
            j++;
        }
    }
    if (rows > 1) {
        int j = 0;
        while (j < cols) {
            int raw = src[1][j];
            unsigned int value = (raw < 0) ? (unsigned int)(-(long long)raw) : (unsigned int)raw;
            int sum = 0;
            while (value != 0U) {
                sum += (int)(value % 10U);
                value /= 10U;
            }
            buf_next[j] = sum;
            j++;
        }
    }

    int i = 0;
    while (i < rows) {
        int row_count = 1;
        const int *row0 = buf_curr;
        const int *row1 = 0;
        const int *row2 = 0;

        if (rows > 1) {
            if (i == 0) {
                row_count = 2;
                row1 = buf_next;
            } else if (i == rows - 1) {
                row_count = 2;
                row0 = buf_prev;
                row1 = buf_curr;
            } else {
                row_count = 3;
                row0 = buf_prev;
                row1 = buf_curr;
                row2 = buf_next;
            }
        }

        if (cols > 0) {
            int acc0 = 0;
            int c_end0 = (cols > 1) ? 1 : 0;
            int cc0 = 0;
            while (cc0 <= c_end0) {
                acc0 += row0[cc0];
                if (row_count >= 2) {
                    acc0 += row1[cc0];
                }
                if (row_count == 3) {
                    acc0 += row2[cc0];
                }
                cc0++;
            }
            dst[i][0] = acc0;
        }

        if (cols > 2) {
            int j = 1;
            while (j < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

                vint32m1_t left = __riscv_vle32_v_i32m1(&row0[j - 1], vl);
                vint32m1_t mid = __riscv_vle32_v_i32m1(&row0[j], vl);
                vint32m1_t right = __riscv_vle32_v_i32m1(&row0[j + 1], vl);

                if (row_count >= 2) {
                    vint32m1_t l1 = __riscv_vle32_v_i32m1(&row1[j - 1], vl);
                    vint32m1_t m1 = __riscv_vle32_v_i32m1(&row1[j], vl);
                    vint32m1_t r1 = __riscv_vle32_v_i32m1(&row1[j + 1], vl);
                    left = __riscv_vadd_vv_i32m1(left, l1, vl);
                    mid = __riscv_vadd_vv_i32m1(mid, m1, vl);
                    right = __riscv_vadd_vv_i32m1(right, r1, vl);
                }

                if (row_count == 3) {
                    vint32m1_t l2 = __riscv_vle32_v_i32m1(&row2[j - 1], vl);
                    vint32m1_t m2 = __riscv_vle32_v_i32m1(&row2[j], vl);
                    vint32m1_t r2 = __riscv_vle32_v_i32m1(&row2[j + 1], vl);
                    left = __riscv_vadd_vv_i32m1(left, l2, vl);
                    mid = __riscv_vadd_vv_i32m1(mid, m2, vl);
                    right = __riscv_vadd_vv_i32m1(right, r2, vl);
                }

                vint32m1_t sum = __riscv_vadd_vv_i32m1(left, mid, vl);
                sum = __riscv_vadd_vv_i32m1(sum, right, vl);
                __riscv_vse32_v_i32m1(&dst[i][j], sum, vl);

                j += (int)vl;
            }
        }

        if (cols > 1) {
            int acc1 = 0;
            int c_begin1 = cols - 2;
            int cc1 = c_begin1;
            while (cc1 < cols) {
                acc1 += row0[cc1];
                if (row_count >= 2) {
                    acc1 += row1[cc1];
                }
                if (row_count == 3) {
                    acc1 += row2[cc1];
                }
                cc1++;
            }
            dst[i][cols - 1] = acc1;
        }

        if (i + 1 < rows) {
            int *old_prev = buf_prev;
            buf_prev = buf_curr;
            buf_curr = buf_next;
            buf_next = old_prev;

            if (i + 2 < rows) {
                int j = 0;
                while (j < cols) {
                    int raw = src[i + 2][j];
                    unsigned int value = (raw < 0) ? (unsigned int)(-(long long)raw) : (unsigned int)raw;
                    int sum = 0;
                    while (value != 0U) {
                        sum += (int)(value % 10U);
                        value /= 10U;
                    }
                    buf_next[j] = sum;
                    j++;
                }
            }
        }

        i++;
    }
}
