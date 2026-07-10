/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5020
 * Dataset record id: teacher::codenet_c497424739177b32_variant_b::grounded_direct_v1
 * sample_id: codenet_c497424739177b32_variant_b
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
int choose_balanced_block(const int *matrix, int rows, int cols, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }

    long long total_sum = 0;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            total_sum += matrix[base + c];
        }
    }

    long long best_gap = 9223372036854775807LL;
    int best_pos = 0;
    long long block_cells = (long long)block_h * (long long)block_w;
    long long all_cells = (long long)rows * (long long)cols;
    long long outer_cells = all_cells - block_cells;

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            long long block_sum = 0;

            for (int r = 0; r < block_h; ++r) {
                int base = (top + r) * cols + left;
                for (int c = 0; c < block_w; ++c) {
                    block_sum += matrix[base + c];
                }
            }

            long long block_avg = block_sum / block_cells;
            long long outer_avg = 0;
            if (outer_cells > 0) {
                outer_avg = (total_sum - block_sum) / outer_cells;
            }

            long long gap = block_avg - outer_avg;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < best_gap) {
                best_gap = gap;
                best_pos = top * cols + left;
            }
        }
    }

    return best_pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int choose_balanced_block(const int *matrix, int rows, int cols, int block_h, int block_w)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vsum_total = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint64m1_t zero = __riscv_vmv_v_x_i64m1(0, 1);

    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(matrix + base + c, vl);
            vsum_total = __riscv_vwmacc_vx_i64m2(vsum_total, (int64_t)1, v, vl);
            c += (int)vl;
        }
    }

    vint64m1_t total_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_total, zero, vlmax);
    long long total_sum = (long long)__riscv_vmv_x_s_i64m1_i64(total_red);

    long long best_gap = 9223372036854775807LL;
    int best_pos = 0;
    long long block_cells = (long long)block_h * (long long)block_w;
    long long all_cells = (long long)rows * (long long)cols;
    long long outer_cells = all_cells - block_cells;

    for (int top = 0; top <= rows - block_h; ++top) {
        for (int left = 0; left <= cols - block_w; ++left) {
            vint64m2_t vsum_block = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int r = 0; r < block_h; ++r) {
                int base = (top + r) * cols + left;
                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1(matrix + base + c, vl);
                    vsum_block = __riscv_vwmacc_vx_i64m2(vsum_block, (int64_t)1, v, vl);
                    c += (int)vl;
                }
            }

            vint64m1_t block_red = __riscv_vredsum_vs_i64m2_i64m1(vsum_block, zero, vlmax);
            long long block_sum = (long long)__riscv_vmv_x_s_i64m1_i64(block_red);

            long long block_avg = block_sum / block_cells;
            long long outer_avg = 0;
            if (outer_cells > 0) {
                outer_avg = (total_sum - block_sum) / outer_cells;
            }

            long long gap = block_avg - outer_avg;
            if (gap < 0) {
                gap = -gap;
            }

            if (gap < best_gap) {
                best_gap = gap;
                best_pos = top * cols + left;
            }
        }
    }

    return best_pos;
}
