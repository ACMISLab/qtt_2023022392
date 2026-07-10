/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3691
 * Dataset record id: teacher::codenet_8d4d2d3f20e6223d_variant_b::grounded_direct_v1
 * sample_id: codenet_8d4d2d3f20e6223d_variant_b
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
int prune_column_and_accumulate_tiles(float *matrix, int rows, int *cols, int index, int keep_left, float *tile_sums) {
    if (matrix == 0 || cols == 0 || rows <= 0 || *cols <= 1) {
        return -1;
    }

    int old_cols = *cols;
    if (index < 0 || index >= old_cols) {
        return -2;
    }

    int remove_col = keep_left ? index + 1 : index;
    if (remove_col >= old_cols) {
        remove_col = old_cols - 1;
    }
    int new_cols = old_cols - 1;

    for (int r = 0; r < rows; ++r) {
        float *src = matrix + r * old_cols;
        float *dst = matrix + r * new_cols;
        int w = 0;

        for (int c = 0; c < old_cols; ++c) {
            if (c == remove_col) {
                continue;
            }
            dst[w++] = src[c];
        }
    }

    *cols = new_cols;

    int out = 0;
    for (int r = 0; r + 1 < rows; r += 2) {
        float *row0 = matrix + r * new_cols;
        float *row1 = matrix + (r + 1) * new_cols;

        for (int c = 0; c + 1 < new_cols; c += 2) {
            float block_sum = row0[c] + row0[c + 1] + row1[c] + row1[c + 1];
            if (tile_sums) {
                tile_sums[out] = block_sum;
            }
            ++out;
        }
    }

    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_column_and_accumulate_tiles(float *matrix, int rows, int *cols, int index, int keep_left, float *tile_sums)
{
    if (matrix == 0 || cols == 0 || rows <= 0 || *cols <= 1) {
        return -1;
    }

    int old_cols = *cols;
    if (index < 0 || index >= old_cols) {
        return -2;
    }

    int remove_col = keep_left ? index + 1 : index;
    if (remove_col >= old_cols) {
        remove_col = old_cols - 1;
    }
    int new_cols = old_cols - 1;
    int left_len = remove_col;
    int right_len = old_cols - remove_col - 1;

    for (int r = 0; r < rows; ++r) {
        float *src = matrix + (long)r * old_cols;
        float *dst = matrix + (long)r * new_cols;

        int remaining = left_len;
        const float *ps = src;
        float *pd = dst;
        while (remaining > 0) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remaining);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(ps, vl);
            __riscv_vse32_v_f32m1(pd, v, vl);
            ps += vl;
            pd += vl;
            remaining -= (int)vl;
        }

        remaining = right_len;
        ps = src + remove_col + 1;
        pd = dst + remove_col;
        while (remaining > 0) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remaining);
            vfloat32m1_t v = __riscv_vle32_v_f32m1(ps, vl);
            __riscv_vse32_v_f32m1(pd, v, vl);
            ps += vl;
            pd += vl;
            remaining -= (int)vl;
        }
    }

    *cols = new_cols;

    int row_pairs = rows >> 1;
    int col_pairs = new_cols >> 1;
    int out = row_pairs * col_pairs;
    if (!tile_sums || out == 0) {
        return out;
    }

    long pair_stride = 2 * (long)sizeof(float);
    int out_base = 0;
    for (int r = 0; r + 1 < rows; r += 2) {
        float *row0 = matrix + (long)r * new_cols;
        float *row1 = matrix + (long)(r + 1) * new_cols;

        int p = 0;
        while (p < col_pairs) {
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(col_pairs - p));
            float *row0_even = row0 + (long)(2 * p);
            float *row1_even = row1 + (long)(2 * p);

            vfloat32m1_t a0 = __riscv_vlse32_v_f32m1(row0_even, pair_stride, vl);
            vfloat32m1_t a1 = __riscv_vlse32_v_f32m1(row0_even + 1, pair_stride, vl);
            vfloat32m1_t b0 = __riscv_vlse32_v_f32m1(row1_even, pair_stride, vl);
            vfloat32m1_t b1 = __riscv_vlse32_v_f32m1(row1_even + 1, pair_stride, vl);

            vfloat32m1_t sum = __riscv_vfadd_vv_f32m1(a0, a1, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b0, vl);
            sum = __riscv_vfadd_vv_f32m1(sum, b1, vl);
            __riscv_vse32_v_f32m1(tile_sums + out_base + p, sum, vl);
            p += (int)vl;
        }
        out_base += col_pairs;
    }

    return out;
}
