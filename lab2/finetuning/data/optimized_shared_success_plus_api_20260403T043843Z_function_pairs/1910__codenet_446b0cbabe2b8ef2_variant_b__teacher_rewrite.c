/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1910
 * Dataset record id: teacher::codenet_446b0cbabe2b8ef2_variant_b::grounded_direct_v1
 * sample_id: codenet_446b0cbabe2b8ef2_variant_b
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
int aggregate_common_block_stats(
    int rows,
    int cols,
    const float grid[rows][cols],
    int r1,
    int c1,
    int r2,
    int c2,
    int max_log2_block,
    float stats[4]
) {
    if (rows <= 0 || cols <= 0 || max_log2_block < 0 || grid == 0 || stats == 0) {
        return -1;
    }

    if (r1 < 0) r1 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 < 0) c1 = 0;
    if (c1 >= cols) c1 = cols - 1;
    if (r2 < 0) r2 = 0;
    if (r2 >= rows) r2 = rows - 1;
    if (c2 < 0) c2 = 0;
    if (c2 >= cols) c2 = cols - 1;

    int capped_log2 = max_log2_block;
    if (capped_log2 > 30) capped_log2 = 30;

    int common_level = 0;
    for (int k = capped_log2; k >= 0; --k) {
        int block_size = 1 << k;
        if (block_size > rows || block_size > cols) {
            continue;
        }

        int b1r = r1 / block_size;
        int b1c = c1 / block_size;
        int b2r = r2 / block_size;
        int b2c = c2 / block_size;

        if (b1r == b2r && b1c == b2c) {
            common_level = k;
            break;
        }
    }

    int block_size = 1 << common_level;
    int top = (r1 / block_size) * block_size;
    int left = (c1 / block_size) * block_size;
    int bottom = top + block_size;
    int right = left + block_size;

    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;

    float sum = 0.0f;
    float min_val = grid[top][left];
    float max_val = grid[top][left];
    int count = 0;

    for (int i = top; i < bottom; ++i) {
        for (int j = left; j < right; ++j) {
            float v = grid[i][j];
            sum += v;
            if (v < min_val) min_val = v;
            if (v > max_val) max_val = v;
            ++count;
        }
    }

    stats[0] = sum;
    stats[1] = (count > 0) ? (sum / (float)count) : 0.0f;
    stats[2] = min_val;
    stats[3] = max_val;

    return block_size;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int aggregate_common_block_stats(int rows, int cols, const float grid[rows][cols], int r1, int c1, int r2, int c2, int max_log2_block, float stats[4])
{
    if (rows <= 0 || cols <= 0 || max_log2_block < 0 || grid == 0 || stats == 0) {
        return -1;
    }

    if (r1 < 0) r1 = 0;
    if (r1 >= rows) r1 = rows - 1;
    if (c1 < 0) c1 = 0;
    if (c1 >= cols) c1 = cols - 1;
    if (r2 < 0) r2 = 0;
    if (r2 >= rows) r2 = rows - 1;
    if (c2 < 0) c2 = 0;
    if (c2 >= cols) c2 = cols - 1;

    int capped_log2 = max_log2_block;
    if (capped_log2 > 30) capped_log2 = 30;

    int common_level = 0;
    for (int k = capped_log2; k >= 0; --k) {
        int bs = 1 << k;
        if (bs > rows || bs > cols) {
            continue;
        }

        int b1r = r1 / bs;
        int b1c = c1 / bs;
        int b2r = r2 / bs;
        int b2c = c2 / bs;

        if (b1r == b2r && b1c == b2c) {
            common_level = k;
            break;
        }
    }

    int block_size = 1 << common_level;
    int top = (r1 / block_size) * block_size;
    int left = (c1 / block_size) * block_size;
    int bottom = top + block_size;
    int right = left + block_size;

    if (bottom > rows) bottom = rows;
    if (right > cols) right = cols;

    int width = right - left;
    int height = bottom - top;
    int count = width * height;

    float min_val = grid[top][left];
    float max_val = min_val;
    float tail_sum = 0.0f;

    size_t vl = __riscv_vsetvl_e32m1((size_t)width);
    int vl_i = (int)vl;
    int vec_width = width - (width % vl_i);

    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    vfloat32m1_t vmin = __riscv_vfmv_v_f_f32m1(INFINITY, vl);
    vfloat32m1_t vmax = __riscv_vfmv_v_f_f32m1(-INFINITY, vl);

    for (int i = top; i < bottom; ++i) {
        const float *row = &grid[i][left];
        int j = 0;
        for (; j < vec_width; j += vl_i) {
            vfloat32m1_t v = __riscv_vle32_v_f32m1(row + j, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
            vmin = __riscv_vfmin_vv_f32m1(vmin, v, vl);
            vmax = __riscv_vfmax_vv_f32m1(vmax, v, vl);
        }
        for (; j < width; ++j) {
            float x = row[j];
            tail_sum += x;
            if (x < min_val) min_val = x;
            if (x > max_val) max_val = x;
        }
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    float sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vl)) + tail_sum;

    float vec_min =
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmin_vs_f32m1_f32m1(vmin, __riscv_vfmv_v_f_f32m1(INFINITY, vl), vl));
    float vec_max =
        __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m1_f32m1(vmax, __riscv_vfmv_v_f_f32m1(-INFINITY, vl), vl));

    if (vec_min < min_val) min_val = vec_min;
    if (vec_max > max_val) max_val = vec_max;

    stats[0] = sum;
    stats[1] = (count > 0) ? (sum / (float)count) : 0.0f;
    stats[2] = min_val;
    stats[3] = max_val;

    return block_size;
}
