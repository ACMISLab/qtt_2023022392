/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0298
 * Dataset record id: teacher::codenet_00bfe0c94298f010_variant_b::grounded_direct_v1
 * sample_id: codenet_00bfe0c94298f010_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int build_block_sum_pyramid(const float *input, float *pyramid, int rows, int cols, int max_level)
{
    if (!input || !pyramid || rows <= 0 || cols <= 0 || max_level < 0) {
        return 0;
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * cols;
        float *dst_row = pyramid + r * cols;
        for (int c = 0; c < cols; ++c) {
            dst_row[c] = src_row[c];
        }
    }

    int built_levels = 1;
    for (int level = 0; level < max_level; ++level) {
        if (level >= 30) {
            break;
        }

        int stride = 1 << level;
        const float *prev = pyramid + level * plane;
        float *next = pyramid + (level + 1) * plane;

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float sum = prev[r * cols + c];

                int r2 = r + stride;
                int c2 = c + stride;

                if (r2 < rows) {
                    sum += prev[r2 * cols + c];
                }
                if (c2 < cols) {
                    sum += prev[r * cols + c2];
                }
                if (r2 < rows && c2 < cols) {
                    sum += prev[r2 * cols + c2];
                }

                next[r * cols + c] = sum;
            }
        }

        ++built_levels;
    }

    return built_levels;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_block_sum_pyramid(const float *input, float *pyramid, int rows, int cols, int max_level)
{
    if (!input || !pyramid || rows <= 0 || cols <= 0 || max_level < 0) {
        return 0;
    }

    int plane = rows * cols;
    for (int r = 0; r < rows; ++r) {
        const float *src_row = input + r * cols;
        float *dst_row = pyramid + r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src_row + c, vl);
            __riscv_vse32_v_f32m1(dst_row + c, v, vl);
            c += (int)vl;
        }
    }

    int built_levels = 1;
    for (int level = 0; level < max_level; ++level) {
        if (level >= 30) {
            break;
        }

        int stride = 1 << level;
        const float *prev = pyramid + level * plane;
        float *next = pyramid + (level + 1) * plane;
        int col_main = cols - stride;
        if (col_main < 0) {
            col_main = 0;
        }
        int row_main = rows - stride;
        if (row_main < 0) {
            row_main = 0;
        }

        for (int r = 0; r < row_main; ++r) {
            const float *prev_row = prev + r * cols;
            float *next_row = next + r * cols;
            const float *prev_row2 = prev + (r + stride) * cols;

            int c = 0;
            while (c < col_main) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(col_main - c));
                vfloat32m1_t vsum = __riscv_vle32_v_f32m1(prev_row + c, vl);

                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(prev_row2 + c, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vdown, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(prev_row + c + stride, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);

                vfloat32m1_t vdiag = __riscv_vle32_v_f32m1(prev_row2 + c + stride, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vdiag, vl);
                __riscv_vse32_v_f32m1(next_row + c, vsum, vl);
                c += (int)vl;
            }

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t vsum = __riscv_vle32_v_f32m1(prev_row + c, vl);

                vfloat32m1_t vdown = __riscv_vle32_v_f32m1(prev_row2 + c, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vdown, vl);
                __riscv_vse32_v_f32m1(next_row + c, vsum, vl);
                c += (int)vl;
            }
        }

        for (int r = row_main; r < rows; ++r) {
            const float *prev_row = prev + r * cols;
            float *next_row = next + r * cols;

            int c = 0;
            while (c < col_main) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(col_main - c));
                vfloat32m1_t vsum = __riscv_vle32_v_f32m1(prev_row + c, vl);
                vfloat32m1_t vright = __riscv_vle32_v_f32m1(prev_row + c + stride, vl);
                vsum = __riscv_vfadd_vv_f32m1(vsum, vright, vl);
                __riscv_vse32_v_f32m1(next_row + c, vsum, vl);
                c += (int)vl;
            }

            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vfloat32m1_t vsum = __riscv_vle32_v_f32m1(prev_row + c, vl);
                __riscv_vse32_v_f32m1(next_row + c, vsum, vl);
                c += (int)vl;
            }
        }

        ++built_levels;
    }

    return built_levels;
}
