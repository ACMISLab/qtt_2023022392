/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4085
 * Dataset record id: teacher::codenet_9d37b58e6d136df3_variant_b::grounded_direct_v1
 * sample_id: codenet_9d37b58e6d136df3_variant_b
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
int choose_max_block_from_grid(const int *grid, int rows, int cols,
                               int block_h, int block_w,
                               int step_h, int step_w,
                               int *out_row, int *out_col) {
    if (grid == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    if (block_h > rows || block_w > cols) {
        if (out_row) *out_row = -1;
        if (out_col) *out_col = -1;
        return 0;
    }

    if (step_h <= 0) step_h = 1;
    if (step_w <= 0) step_w = 1;

    int best_sum = 0;
    int best_r = 0;
    int best_c = 0;
    int has_candidate = 0;

    for (int br = 0; br + block_h <= rows; br += step_h) {
        for (int bc = 0; bc + block_w <= cols; bc += step_w) {
            int sum = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = grid + (br + r) * cols + bc;
                for (int c = 0; c < block_w; ++c) {
                    sum += row_ptr[c];
                }
            }

            if (!has_candidate || sum > best_sum) {
                best_sum = sum;
                best_r = br;
                best_c = bc;
                has_candidate = 1;
            }
        }
    }

    if (out_row) *out_row = has_candidate ? best_r : -1;
    if (out_col) *out_col = has_candidate ? best_c : -1;
    return has_candidate ? best_sum : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_max_block_from_grid(const int *grid, int rows, int cols, int block_h, int block_w, int step_h, int step_w, int *out_row, int *out_col)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }

    if (block_h > rows || block_w > cols) {
        if (out_row) *out_row = -1;
        if (out_col) *out_col = -1;
        return 0;
    }

    if (step_h <= 0) step_h = 1;
    if (step_w <= 0) step_w = 1;

    int best_sum = 0;
    int best_r = 0;
    int best_c = 0;
    int has_candidate = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int br = 0; br + block_h <= rows; br += step_h) {
        for (int bc = 0; bc + block_w <= cols; bc += step_w) {
            int sum = 0;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = grid + (br + r) * cols + bc;
                vint32m1_t vacc = vzero;
                int remaining = block_w;
                int c = 0;
                while (remaining >= (int)vlmax) {
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vlmax);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
                    c += (int)vlmax;
                    remaining -= (int)vlmax;
                }

                int tail_sum = 0;
                for (int t = 0; t < remaining; ++t) {
                    tail_sum += row_ptr[c + t];
                }

                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                int32_t lane0 = 0;
                __riscv_vse32_v_i32m1(&lane0, vred, 1);
                sum += (int)lane0 + tail_sum;
            }

            if (!has_candidate || sum > best_sum) {
                best_sum = sum;
                best_r = br;
                best_c = bc;
                has_candidate = 1;
            }
        }
    }

    if (out_row) *out_row = has_candidate ? best_r : -1;
    if (out_col) *out_col = has_candidate ? best_c : -1;
    return has_candidate ? best_sum : 0;
}
