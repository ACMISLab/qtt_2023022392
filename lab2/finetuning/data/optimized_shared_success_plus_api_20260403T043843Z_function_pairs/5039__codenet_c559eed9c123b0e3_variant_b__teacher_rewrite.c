/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5039
 * Dataset record id: teacher::codenet_c559eed9c123b0e3_variant_b::grounded_direct_v1
 * sample_id: codenet_c559eed9c123b0e3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void summarize_block_runs(const int *matrix, int rows, int cols, int block_h, int block_w,
                          int *best_block_sum, int *best_block_row, int *best_block_col,
                          int *most_repeated_sum, int *most_repeated_count)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        if (best_block_sum) *best_block_sum = 0;
        if (best_block_row) *best_block_row = -1;
        if (best_block_col) *best_block_col = -1;
        if (most_repeated_sum) *most_repeated_sum = 0;
        if (most_repeated_count) *most_repeated_count = 0;
        return;
    }

    int max_sum = 0;
    int max_r = 0;
    int max_c = 0;
    int current_sum = 0;
    int current_count = 0;
    int repeat_sum = 0;
    int repeat_count = 0;
    int first = 1;

    for (int r = 0; r <= rows - block_h; ++r) {
        for (int c = 0; c <= cols - block_w; ++c) {
            int s = 0;
            for (int br = 0; br < block_h; ++br) {
                int base = (r + br) * cols + c;
                for (int bc = 0; bc < block_w; ++bc) {
                    s += matrix[base + bc];
                }
            }

            if (first) {
                max_sum = s;
                max_r = r;
                max_c = c;
                current_sum = s;
                current_count = 1;
                repeat_sum = s;
                repeat_count = 1;
                first = 0;
            } else {
                if (s > max_sum) {
                    max_sum = s;
                    max_r = r;
                    max_c = c;
                }

                if (s == current_sum) {
                    ++current_count;
                } else {
                    if (repeat_count < current_count) {
                        repeat_count = current_count;
                        repeat_sum = current_sum;
                    }
                    current_sum = s;
                    current_count = 1;
                }
            }
        }
    }

    if (repeat_count < current_count) {
        repeat_count = current_count;
        repeat_sum = current_sum;
    }

    if (best_block_sum) *best_block_sum = max_sum;
    if (best_block_row) *best_block_row = max_r;
    if (best_block_col) *best_block_col = max_c;
    if (most_repeated_sum) *most_repeated_sum = repeat_sum;
    if (most_repeated_count) *most_repeated_count = repeat_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void summarize_block_runs(const int *matrix, int rows, int cols, int block_h, int block_w, int *best_block_sum, int *best_block_row, int *best_block_col, int *most_repeated_sum, int *most_repeated_count)
{
    if (!matrix || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0 ||
        block_h > rows || block_w > cols) {
        if (best_block_sum) *best_block_sum = 0;
        if (best_block_row) *best_block_row = -1;
        if (best_block_col) *best_block_col = -1;
        if (most_repeated_sum) *most_repeated_sum = 0;
        if (most_repeated_count) *most_repeated_count = 0;
        return;
    }

    int max_sum = 0;
    int max_r = 0;
    int max_c = 0;
    int current_sum = 0;
    int current_count = 0;
    int repeat_sum = 0;
    int repeat_count = 0;
    int first = 1;

    const int max_r_bound = rows - block_h;
    const int max_c_bound = cols - block_w;

    for (int r = 0; r <= max_r_bound; ++r) {
        const int *base_r = matrix + r * cols;
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int c = 0; c <= max_c_bound; ++c) {
            int s = 0;
            const int *block_ptr = base_r + c;

            for (int br = 0; br < block_h; ++br) {
                const int *row_ptr = block_ptr + br * cols;
                vint32m1_t vacc = vzero;

                size_t off = 0;
                while (off < (size_t)block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)block_w - off);
                    vint32m1_t v = __riscv_vle32_v_i32m1(row_ptr + off, vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                    off += vl;
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                s += __riscv_vmv_x_s_i32m1_i32(vred);
            }

            if (first) {
                max_sum = s;
                max_r = r;
                max_c = c;
                current_sum = s;
                current_count = 1;
                repeat_sum = s;
                repeat_count = 1;
                first = 0;
            } else {
                if (s > max_sum) {
                    max_sum = s;
                    max_r = r;
                    max_c = c;
                }

                if (s == current_sum) {
                    ++current_count;
                } else {
                    if (repeat_count < current_count) {
                        repeat_count = current_count;
                        repeat_sum = current_sum;
                    }
                    current_sum = s;
                    current_count = 1;
                }
            }
        }
    }

    if (repeat_count < current_count) {
        repeat_count = current_count;
        repeat_sum = current_sum;
    }

    if (best_block_sum) *best_block_sum = max_sum;
    if (best_block_row) *best_block_row = max_r;
    if (best_block_col) *best_block_col = max_c;
    if (most_repeated_sum) *most_repeated_sum = repeat_sum;
    if (most_repeated_count) *most_repeated_count = repeat_count;
}
