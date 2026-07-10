/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1906
 * Dataset record id: teacher::codenet_4434c3f4f66df11f_variant_b::grounded_direct_v1
 * sample_id: codenet_4434c3f4f66df11f_variant_b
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
int max_future_block_delta(const int *mat, int rows, int cols, int block_h, int block_w)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int scan_rows = rows - block_h + 1;
    int scan_cols = cols - block_w + 1;
    int min_seen = 0;
    int seen_first = 0;
    int best_delta = 0;
    int has_delta = 0;

    for (int top = 0; top < scan_rows; ++top) {
        for (int left = 0; left < scan_cols; ++left) {
            int block_sum = 0;
            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = mat + (top + r) * cols + left;
                for (int c = 0; c < block_w; ++c) {
                    block_sum += row_ptr[c];
                }
            }

            if (!seen_first) {
                min_seen = block_sum;
                seen_first = 1;
                continue;
            }

            int delta = block_sum - min_seen;
            if (!has_delta || delta > best_delta) {
                best_delta = delta;
                has_delta = 1;
            }
            if (block_sum < min_seen) {
                min_seen = block_sum;
            }
        }
    }

    return has_delta ? best_delta : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_future_block_delta(const int *mat, int rows, int cols, int block_h, int block_w)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return 0;
    }
    if (block_h > rows || block_w > cols) {
        return 0;
    }

    int scan_rows = rows - block_h + 1;
    int scan_cols = cols - block_w + 1;
    int min_seen = 0;
    int seen_first = 0;
    int best_delta = 0;
    int has_delta = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block_w);

    for (int top = 0; top < scan_rows; ++top) {
        for (int left = 0; left < scan_cols; ++left) {
            int block_sum = 0;

            for (int r = 0; r < block_h; ++r) {
                const int *row_ptr = mat + (top + r) * cols + left;
                vint32m1_t v_acc = __riscv_vmv_v_x_i32m1(0, vlmax);
                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    v_acc = __riscv_vadd_vv_i32m1(v_acc, v, vl);
                    c += (int)vl;
                }

                vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(v_acc, v_zero, vlmax);
                int32_t row_sum = 0;
                __riscv_vse32_v_i32m1(&row_sum, v_red, 1);
                block_sum += (int)row_sum;
            }

            if (!seen_first) {
                min_seen = block_sum;
                seen_first = 1;
                continue;
            }

            int delta = block_sum - min_seen;
            if (!has_delta || delta > best_delta) {
                best_delta = delta;
                has_delta = 1;
            }
            if (block_sum < min_seen) {
                min_seen = block_sum;
            }
        }
    }

    return has_delta ? best_delta : 0;
}
