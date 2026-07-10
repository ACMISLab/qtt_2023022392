/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1704
 * Dataset record id: teacher::codenet_3c820bf08c53de78_variant_b::grounded_direct_v1
 * sample_id: codenet_3c820bf08c53de78_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int neighborhood_scale_with_carry(const int *grid, int rows, int cols, int scale, int *out) {
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (scale < 0) {
        scale = -scale;
    }

    int dropped_carry = 0;

    for (int r = 0; r < rows; ++r) {
        int carry = 0;

        for (int c = 0; c < cols; ++c) {
            int neighborhood_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                int row_base = rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    neighborhood_sum += grid[row_base + cc];
                }
            }

            int prod = neighborhood_sum * scale + carry;
            out[r * cols + c] = prod % 10;
            carry = prod / 10;
        }

        for (int c = 0; c < cols && carry > 0; ++c) {
            int idx = r * cols + c;
            int merged = out[idx] + carry;
            out[idx] = merged % 10;
            carry = merged / 10;
        }

        dropped_carry += carry;
    }

    return dropped_carry;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_scale_with_carry(const int *grid, int rows, int cols, int scale, int *out) {
    if (!grid || !out || rows <= 0 || cols <= 0) {
        return 0;
    }
    if (scale < 0) {
        scale = -scale;
    }

    int dropped_carry = 0;

    for (int r = 0; r < rows; ++r) {
        const int *row_prev = (r > 0) ? (grid + (r - 1) * cols) : 0;
        const int *row_cur = grid + r * cols;
        const int *row_next = (r + 1 < rows) ? (grid + (r + 1) * cols) : 0;
        int *out_row = out + r * cols;

        if (cols == 1) {
            int neighborhood_sum = row_cur[0];
            if (row_prev) {
                neighborhood_sum += row_prev[0];
            }
            if (row_next) {
                neighborhood_sum += row_next[0];
            }
            out_row[0] = neighborhood_sum;
        } else {
            int neighborhood_sum_left = row_cur[0] + row_cur[1];
            if (row_prev) {
                neighborhood_sum_left += row_prev[0] + row_prev[1];
            }
            if (row_next) {
                neighborhood_sum_left += row_next[0] + row_next[1];
            }
            out_row[0] = neighborhood_sum_left;

            for (int c = 1; c < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_prev) {
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + c + 1), vl);

                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                {
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + c + 1), vl);

                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                if (row_next) {
                    vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c), vl);
                    vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row_next + c + 1), vl);

                    vint32m1_t vrow = __riscv_vadd_vv_i32m1(vleft, vmid, vl);
                    vrow = __riscv_vadd_vv_i32m1(vrow, vright, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
                }

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
                c += (int)vl;
            }

            int last_c = cols - 1;
            int neighborhood_sum_right = row_cur[last_c - 1] + row_cur[last_c];
            if (row_prev) {
                neighborhood_sum_right += row_prev[last_c - 1] + row_prev[last_c];
            }
            if (row_next) {
                neighborhood_sum_right += row_next[last_c - 1] + row_next[last_c];
            }
            out_row[last_c] = neighborhood_sum_right;
        }

        int carry = 0;
        for (int c = 0; c < cols; ++c) {
            int prod = out_row[c] * scale + carry;
            out_row[c] = prod % 10;
            carry = prod / 10;
        }

        for (int c = 0; c < cols && carry > 0; ++c) {
            int merged = out_row[c] + carry;
            out_row[c] = merged % 10;
            carry = merged / 10;
        }

        dropped_carry += carry;
    }

    return dropped_carry;
}
