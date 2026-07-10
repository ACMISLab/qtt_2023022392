/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6570
 * Dataset record id: teacher::codenet_14c8153bfba2b81a_variant_b::typed_lane_retry_v1
 * sample_id: codenet_14c8153bfba2b81a_variant_b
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
int select_best_future_column(const int grid[10][10], int index, int radius, int *best_score_out)
{
    if (index < -1) {
        index = -1;
    }
    if (index >= 9) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }
    if (radius < 0) {
        radius = 0;
    }

    int best_col = -1;
    int best_score = 0;
    int has_best = 0;

    for (int i = index + 1; i < 10; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right > 9) {
            right = 9;
        }

        int score = 0;
        for (int r = 0; r < 10; ++r) {
            const int *row_ptr = grid[r];
            for (int c = left; c <= right; ++c) {
                score += row_ptr[c];
            }
        }

        if (!has_best || score > best_score) {
            best_score = score;
            best_col = i;
            has_best = 1;
        }
    }

    if (best_score_out) {
        *best_score_out = has_best ? best_score : 0;
    }
    return best_col;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_best_future_column(const int grid[10][10], int index, int radius, int *best_score_out)
{
    if (index < -1) {
        index = -1;
    }
    if (index >= 9) {
        if (best_score_out) {
            *best_score_out = 0;
        }
        return -1;
    }
    if (radius < 0) {
        radius = 0;
    }

    int32_t col_sum[10];
    int col = 0;
    while (col < 10) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(10 - col));
        vint32m1_t vsum = __riscv_vle32_v_i32m1((const int32_t *)&grid[0][col], vl);
        for (int r = 1; r < 10; ++r) {
            vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)&grid[r][col], vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vrow, vl);
        }
        __riscv_vse32_v_i32m1(&col_sum[col], vsum, vl);
        col += (int)vl;
    }

    int prefix[11];
    prefix[0] = 0;
    for (int c = 0; c < 10; ++c) {
        prefix[c + 1] = prefix[c] + (int)col_sum[c];
    }

    int best_col = -1;
    int best_score = 0;
    int has_best = 0;

    for (int i = index + 1; i < 10; ++i) {
        int left = i - radius;
        int right = i + radius;
        if (left < 0) {
            left = 0;
        }
        if (right > 9) {
            right = 9;
        }

        int score = prefix[right + 1] - prefix[left];

        if (!has_best || score > best_score) {
            best_score = score;
            best_col = i;
            has_best = 1;
        }
    }

    if (best_score_out) {
        *best_score_out = has_best ? best_score : 0;
    }
    return best_col;
}
