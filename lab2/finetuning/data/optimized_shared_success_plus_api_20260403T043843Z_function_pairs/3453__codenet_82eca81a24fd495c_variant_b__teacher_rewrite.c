/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3453
 * Dataset record id: teacher::codenet_82eca81a24fd495c_variant_b::grounded_direct_v1
 * sample_id: codenet_82eca81a24fd495c_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: mat2d_fp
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
void update_pyramid_cell(float **levels, const int *rows, const int *cols, int level_count, int leaf_row, int leaf_col, float value) {
    if (levels == 0 || rows == 0 || cols == 0 || level_count <= 0) {
        return;
    }

    int level = level_count - 1;
    if (leaf_row < 0 || leaf_col < 0 || leaf_row >= rows[level] || leaf_col >= cols[level]) {
        return;
    }

    levels[level][leaf_row * cols[level] + leaf_col] = value;

    while (level > 0) {
        int parent_row = leaf_row >> 1;
        int parent_col = leaf_col >> 1;
        int base_row = parent_row << 1;
        int base_col = parent_col << 1;

        float sum = 0.0f;
        int count = 0;

        for (int dr = 0; dr < 2; ++dr) {
            int r = base_row + dr;
            if (r >= rows[level]) {
                continue;
            }
            for (int dc = 0; dc < 2; ++dc) {
                int c = base_col + dc;
                if (c >= cols[level]) {
                    continue;
                }
                sum += levels[level][r * cols[level] + c];
                ++count;
            }
        }

        levels[level - 1][parent_row * cols[level - 1] + parent_col] = (count > 0) ? (sum / (float)count) : 0.0f;

        leaf_row = parent_row;
        leaf_col = parent_col;
        --level;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_pyramid_cell(float **levels, const int *rows, const int *cols, int level_count, int leaf_row, int leaf_col, float value)
{
    if (levels == 0 || rows == 0 || cols == 0 || level_count <= 0) {
        return;
    }

    int level = level_count - 1;
    if (leaf_row < 0 || leaf_col < 0 || leaf_row >= rows[level] || leaf_col >= cols[level]) {
        return;
    }

    levels[level][leaf_row * cols[level] + leaf_col] = value;

    while (level > 0) {
        int parent_row = leaf_row >> 1;
        int parent_col = leaf_col >> 1;
        const int base_row = parent_row << 1;
        const int base_col = parent_col << 1;

        const int rows_l = rows[level];
        const int cols_l = cols[level];
        float *lvl = levels[level];

        float sum = 0.0f;
        int count = 0;

        int valid_rows = rows_l - base_row;
        if (valid_rows > 2) valid_rows = 2;
        int valid_cols = cols_l - base_col;
        if (valid_cols > 2) valid_cols = 2;

        if (valid_rows > 0 && valid_cols > 0) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)valid_cols);
            vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);

            const float *row0 = lvl + base_row * cols_l + base_col;
            if (valid_rows >= 1) {
                vfloat32m1_t v0 = __riscv_vle32_v_f32m1(row0, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, v0, vl);
                count += valid_cols;
            }
            if (valid_rows == 2) {
                const float *row1 = row0 + cols_l;
                vfloat32m1_t v1 = __riscv_vle32_v_f32m1(row1, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, v1, vl);
                count += valid_cols;
            }

            sum = __riscv_vfmv_f_s_f32m1_f32(
                __riscv_vfredusum_vs_f32m1_f32m1(vsum, __riscv_vfmv_v_f_f32m1(0.0f, 1), vl));
        }

        levels[level - 1][parent_row * cols[level - 1] + parent_col] =
            (count > 0) ? (sum / (float)count) : 0.0f;

        leaf_row = parent_row;
        leaf_col = parent_col;
        --level;
    }
}
