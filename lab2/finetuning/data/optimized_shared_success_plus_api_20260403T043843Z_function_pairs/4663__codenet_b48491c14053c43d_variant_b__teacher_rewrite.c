/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4663
 * Dataset record id: teacher::codenet_b48491c14053c43d_variant_b::grounded_direct_v1
 * sample_id: codenet_b48491c14053c43d_variant_b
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
int optimize_window_chain(const float *matrix, int rows, int cols, int depth, int prev_col,
                          int *chosen_cols, int *best_cols, float current_score, float *best_score)
{
    if (!matrix || !chosen_cols || !best_cols || !best_score || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (depth == rows) {
        if (current_score > *best_score) {
            *best_score = current_score;
            for (int r = 0; r < rows; ++r) {
                best_cols[r] = chosen_cols[r];
            }
            return 1;
        }
        return 0;
    }

    int updated = 0;
    for (int c = 0; c < cols; ++c) {
        if (prev_col >= 0) {
            int delta = c - prev_col;
            if (delta < 0) {
                delta = -delta;
            }
            if (delta > 2) {
                continue;
            }
        }

        float local_sum = 0.0f;
        for (int dr = -1; dr <= 1; ++dr) {
            int rr = depth + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            for (int dc = -1; dc <= 1; ++dc) {
                int cc = c + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                local_sum += matrix[rr * cols + cc];
            }
        }

        chosen_cols[depth] = c;
        if (optimize_window_chain(matrix, rows, cols, depth + 1, c,
                                  chosen_cols, best_cols,
                                  current_score + local_sum, best_score)) {
            updated = 1;
        }
    }

    return updated;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int optimize_window_chain(const float *matrix, int rows, int cols, int depth, int prev_col, int *chosen_cols, int *best_cols, float current_score, float *best_score)
{
    if (!matrix || !chosen_cols || !best_cols || !best_score || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (depth == rows) {
        if (current_score > *best_score) {
            *best_score = current_score;
            for (int r = 0; r < rows; ++r) {
                best_cols[r] = chosen_cols[r];
            }
            return 1;
        }
        return 0;
    }

    int updated = 0;
    for (int c = 0; c < cols; ++c) {
        if (prev_col >= 0) {
            int delta = c - prev_col;
            if (delta < 0) {
                delta = -delta;
            }
            if (delta > 2) {
                continue;
            }
        }

        int left = c - 1;
        if (left < 0) {
            left = 0;
        }
        int right = c + 1;
        if (right >= cols) {
            right = cols - 1;
        }
        const int span = right - left + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)span);
        vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vl);

        for (int dr = -1; dr <= 1; ++dr) {
            int rr = depth + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            const float *ptr = matrix + (size_t)rr * (size_t)cols + (size_t)left;
            vfloat32m1_t v = __riscv_vle32_v_f32m1(ptr, vl);
            vsum = __riscv_vfadd_vv_f32m1(vsum, v, vl);
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, (size_t)1);
        float local_sum = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vl));

        chosen_cols[depth] = c;
        if (optimize_window_chain(matrix, rows, cols, depth + 1, c,
                                  chosen_cols, best_cols,
                                  current_score + local_sum, best_score)) {
            updated = 1;
        }
    }

    return updated;
}
