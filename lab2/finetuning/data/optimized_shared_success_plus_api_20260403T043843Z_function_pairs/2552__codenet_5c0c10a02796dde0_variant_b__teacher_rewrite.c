/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2552
 * Dataset record id: teacher::codenet_5c0c10a02796dde0_variant_b::grounded_direct_v1
 * sample_id: codenet_5c0c10a02796dde0_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int update_pyramid_cell_average(float *pyramid, int rows, int cols, int max_levels,
                                int changed_row, int changed_col, float new_value)
{
    int offsets[32];
    int heights[32];
    int widths[32];
    int levels_to_use;
    int level;

    if (pyramid == 0 || rows <= 0 || cols <= 0 || max_levels <= 0) {
        return 0;
    }

    levels_to_use = max_levels;
    if (levels_to_use > 32) {
        levels_to_use = 32;
    }

    offsets[0] = 0;
    heights[0] = rows;
    widths[0] = cols;

    level = 1;
    while (level < levels_to_use) {
        int h = (heights[level - 1] + 1) / 2;
        int w = (widths[level - 1] + 1) / 2;

        if (h <= 0 || w <= 0) {
            levels_to_use = level;
            break;
        }

        offsets[level] = offsets[level - 1] + heights[level - 1] * widths[level - 1];
        heights[level] = h;
        widths[level] = w;
        level += 1;

        if (h == 1 && w == 1) {
            levels_to_use = level;
            break;
        }
    }

    if (changed_row < 0 || changed_row >= heights[0] ||
        changed_col < 0 || changed_col >= widths[0]) {
        return 0;
    }

    pyramid[offsets[0] + changed_row * widths[0] + changed_col] = new_value;

    level = 0;
    while (level + 1 < levels_to_use) {
        int parent_row = changed_row >> 1;
        int parent_col = changed_col >> 1;
        int r0 = parent_row << 1;
        int c0 = parent_col << 1;
        int h = heights[level];
        int w = widths[level];
        float *cur = pyramid + offsets[level];
        float *next = pyramid + offsets[level + 1];
        float sum = 0.0f;
        int count = 0;

        if (r0 < h && c0 < w) {
            sum += cur[r0 * w + c0];
            count += 1;
        }
        if (r0 < h && c0 + 1 < w) {
            sum += cur[r0 * w + c0 + 1];
            count += 1;
        }
        if (r0 + 1 < h && c0 < w) {
            sum += cur[(r0 + 1) * w + c0];
            count += 1;
        }
        if (r0 + 1 < h && c0 + 1 < w) {
            sum += cur[(r0 + 1) * w + c0 + 1];
            count += 1;
        }

        if (count == 0) {
            break;
        }

        next[parent_row * widths[level + 1] + parent_col] = sum / (float)count;
        changed_row = parent_row;
        changed_col = parent_col;
        level += 1;
    }

    return level + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_pyramid_cell_average(float *pyramid, int rows, int cols, int max_levels, int changed_row, int changed_col, float new_value)
{
    int offsets[32];
    int heights[32];
    int widths[32];
    int levels_to_use;
    int level;

    if (pyramid == 0 || rows <= 0 || cols <= 0 || max_levels <= 0) {
        return 0;
    }

    levels_to_use = max_levels;
    if (levels_to_use > 32) {
        levels_to_use = 32;
    }

    offsets[0] = 0;
    heights[0] = rows;
    widths[0] = cols;

    level = 1;
    while (level < levels_to_use) {
        int h = (heights[level - 1] + 1) / 2;
        int w = (widths[level - 1] + 1) / 2;

        if (h <= 0 || w <= 0) {
            levels_to_use = level;
            break;
        }

        offsets[level] = offsets[level - 1] + heights[level - 1] * widths[level - 1];
        heights[level] = h;
        widths[level] = w;
        level += 1;

        if (h == 1 && w == 1) {
            levels_to_use = level;
            break;
        }
    }

    if (changed_row < 0 || changed_row >= heights[0] ||
        changed_col < 0 || changed_col >= widths[0]) {
        return 0;
    }

    pyramid[offsets[0] + changed_row * widths[0] + changed_col] = new_value;

    level = 0;
    while (level + 1 < levels_to_use) {
        int parent_row = changed_row >> 1;
        int parent_col = changed_col >> 1;
        int r0 = parent_row << 1;
        int c0 = parent_col << 1;
        int h = heights[level];
        int w = widths[level];
        float *cur = pyramid + offsets[level];
        float *next = pyramid + offsets[level + 1];
        float sum = 0.0f;
        int count = 0;

        if (c0 < w) {
            int span = (c0 + 1 < w) ? 2 : 1;
            if (span == 2) {
                size_t vl = __riscv_vsetvl_e32m1(2);
                vfloat32m1_t vsumv = __riscv_vle32_v_f32m1(cur + r0 * w + c0, vl);
                count = 2;

                if (r0 + 1 < h) {
                    vfloat32m1_t vrow1 = __riscv_vle32_v_f32m1(cur + (r0 + 1) * w + c0, vl);
                    vsumv = __riscv_vfadd_vv_f32m1(vsumv, vrow1, vl);
                    count += 2;
                }

                float zero_buf[1] = {0.0f};
                vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(zero_buf, 1UL);
                vfloat32m1_t red = __riscv_vfredusum_vs_f32m1_f32m1(vsumv, acc0, vl);
                float red_buf[1];
                __riscv_vse32_v_f32m1(red_buf, red, 1UL);
                sum = red_buf[0];
            } else {
                sum = cur[r0 * w + c0];
                count = 1;
                if (r0 + 1 < h) {
                    sum += cur[(r0 + 1) * w + c0];
                    count += 1;
                }
            }
        }

        if (count == 0) {
            break;
        }

        next[parent_row * widths[level + 1] + parent_col] = sum / (float)count;
        changed_row = parent_row;
        changed_col = parent_col;
        level += 1;
    }

    return level + 1;
}
