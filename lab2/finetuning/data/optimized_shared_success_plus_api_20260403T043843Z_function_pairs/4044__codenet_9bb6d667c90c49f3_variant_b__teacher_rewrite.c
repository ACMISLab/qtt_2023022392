/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4044
 * Dataset record id: teacher::codenet_9bb6d667c90c49f3_variant_b::grounded_direct_v1
 * sample_id: codenet_9bb6d667c90c49f3_variant_b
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
void compute_binary_grid_manhattan(
    const unsigned char *grid,
    int rows,
    int cols,
    int *cost,
    int *row_count,
    int *col_count,
    long long *row_dist,
    long long *col_dist)
{
    if (!grid || !cost || !row_count || !col_count || !row_dist || !col_dist || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        row_count[r] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        col_count[c] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        const unsigned char *row_ptr = grid + (long long)r * cols;
        for (int c = 0; c < cols; ++c) {
            if (row_ptr[c] != 0) {
                row_count[r] += 1;
                col_count[c] += 1;
            }
        }
    }

    long long total_ones = 0;
    long long right_count = 0;
    long long right_pos = 0;
    for (int r = 0; r < rows; ++r) {
        total_ones += row_count[r];
        right_count += row_count[r];
        right_pos += (long long)row_count[r] * r;
    }

    long long left_count = 0;
    long long left_pos = 0;
    for (int r = 0; r < rows; ++r) {
        long long from_left = left_count * r - left_pos;
        long long from_right = right_pos - right_count * r;
        row_dist[r] = from_left + from_right;

        left_count += row_count[r];
        left_pos += (long long)row_count[r] * r;
        right_count -= row_count[r];
        right_pos -= (long long)row_count[r] * r;
    }

    right_count = 0;
    right_pos = 0;
    for (int c = 0; c < cols; ++c) {
        right_count += col_count[c];
        right_pos += (long long)col_count[c] * c;
    }

    left_count = 0;
    left_pos = 0;
    for (int c = 0; c < cols; ++c) {
        long long from_left = left_count * c - left_pos;
        long long from_right = right_pos - right_count * c;
        col_dist[c] = from_left + from_right;

        left_count += col_count[c];
        left_pos += (long long)col_count[c] * c;
        right_count -= col_count[c];
        right_pos -= (long long)col_count[c] * c;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = cost + (long long)r * cols;
        for (int c = 0; c < cols; ++c) {
            out_row[c] = (total_ones == 0) ? 0 : (int)(row_dist[r] + col_dist[c]);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_binary_grid_manhattan(const unsigned char *grid, int rows, int cols, int *cost, int *row_count, int *col_count, long long *row_dist, long long *col_dist)
{
    if (!grid || !cost || !row_count || !col_count || !row_dist || !col_dist || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        row_count[r] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        col_count[c] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        const unsigned char *row_ptr = grid + (long long)r * cols;
        for (int c = 0; c < cols; ++c) {
            if (row_ptr[c] != 0) {
                row_count[r] += 1;
                col_count[c] += 1;
            }
        }
    }

    long long total_ones = 0;
    long long right_count = 0;
    long long right_pos = 0;
    for (int r = 0; r < rows; ++r) {
        total_ones += row_count[r];
        right_count += row_count[r];
        right_pos += (long long)row_count[r] * r;
    }

    long long left_count = 0;
    long long left_pos = 0;
    for (int r = 0; r < rows; ++r) {
        long long from_left = left_count * r - left_pos;
        long long from_right = right_pos - right_count * r;
        row_dist[r] = from_left + from_right;

        left_count += row_count[r];
        left_pos += (long long)row_count[r] * r;
        right_count -= row_count[r];
        right_pos -= (long long)row_count[r] * r;
    }

    right_count = 0;
    right_pos = 0;
    for (int c = 0; c < cols; ++c) {
        right_count += col_count[c];
        right_pos += (long long)col_count[c] * c;
    }

    left_count = 0;
    left_pos = 0;
    for (int c = 0; c < cols; ++c) {
        long long from_left = left_count * c - left_pos;
        long long from_right = right_pos - right_count * c;
        col_dist[c] = from_left + from_right;

        left_count += col_count[c];
        left_pos += (long long)col_count[c] * c;
        right_count -= col_count[c];
        right_pos -= (long long)col_count[c] * c;
    }

    if (total_ones == 0) {
        for (int r = 0; r < rows; ++r) {
            int *out_row = cost + (long long)r * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vz, vl);
                c += (int)vl;
            }
        }
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = cost + (long long)r * cols;
        int c = 0;
        int64_t row_add = (int64_t)row_dist[r];
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(cols - c));
            vint64m1_t vcol = __riscv_vle64_v_i64m1((const int64_t *)(col_dist + c), vl);
            vint64m1_t vsum64 = __riscv_vadd_vx_i64m1(vcol, row_add, vl);
            vint32mf2_t vsum32 = __riscv_vnsra_wx_i32mf2(vsum64, 0, vl);
            __riscv_vse32_v_i32mf2((int32_t *)(out_row + c), vsum32, vl);
            c += (int)vl;
        }
    }
}
