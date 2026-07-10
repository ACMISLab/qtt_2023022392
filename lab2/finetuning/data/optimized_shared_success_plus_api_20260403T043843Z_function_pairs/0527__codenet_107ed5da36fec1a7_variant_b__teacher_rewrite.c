/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0527
 * Dataset record id: teacher::codenet_107ed5da36fec1a7_variant_b::grounded_direct_v1
 * sample_id: codenet_107ed5da36fec1a7_variant_b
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
int search_window_profile(const int *matrix, int rows, int cols,
                         int window_h, int window_w, int target_sum,
                         int *hit_row, int *hit_col, int *col_profile) {
    if (!matrix || !hit_row || !hit_col || !col_profile ||
        rows <= 0 || cols <= 0 ||
        window_h <= 0 || window_w <= 0 ||
        window_h > rows || window_w > cols) {
        return 0;
    }

    int best_r = 0;
    int best_c = 0;
    int best_diff = -1;

    for (int r = 0; r + window_h <= rows; ++r) {
        for (int c = 0; c + window_w <= cols; ++c) {
            int sum = 0;
            for (int i = 0; i < window_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                for (int j = 0; j < window_w; ++j) {
                    sum += row_ptr[j];
                }
            }

            int diff = sum - target_sum;
            if (diff < 0) diff = -diff;
            if (best_diff < 0 || diff < best_diff) {
                best_diff = diff;
                best_r = r;
                best_c = c;
            }

            if (sum == target_sum) {
                for (int j = 0; j < window_w; ++j) {
                    int col_sum = 0;
                    for (int i = 0; i < window_h; ++i) {
                        col_sum += matrix[(r + i) * cols + (c + j)];
                    }
                    col_profile[j] = col_sum;
                }
                *hit_row = r;
                *hit_col = c;
                return 1;
            }
        }
    }

    for (int j = 0; j < window_w; ++j) {
        int col_sum = 0;
        for (int i = 0; i < window_h; ++i) {
            col_sum += matrix[(best_r + i) * cols + (best_c + j)];
        }
        col_profile[j] = col_sum;
    }
    *hit_row = best_r;
    *hit_col = best_c;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

int search_window_profile(const int *matrix, int rows, int cols, int window_h, int window_w, int target_sum, int *hit_row, int *hit_col, int *col_profile)
{
    if (!matrix || !hit_row || !hit_col || !col_profile || rows <= 0 || cols <= 0 || window_h <= 0 || window_w <= 0 || window_h > rows || window_w > cols) {
        return 0;
    }

    int best_r = 0;
    int best_c = 0;
    int best_diff = -1;

    for (int r = 0; r + window_h <= rows; ++r) {
        for (int c = 0; c + window_w <= cols; ++c) {
            int sum = 0;

            for (int i = 0; i < window_h; ++i) {
                const int *row_ptr = matrix + (r + i) * cols + c;
                int j = 0;
                int rem = window_w;

                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + j), vl);
                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(v, __riscv_vmv_v_x_i32m1(0, vl), vl);
                    sum += __riscv_vmv_x_s_i32m1_i32(red);
                    j += (int)vl;
                    rem -= (int)vl;
                }
            }

            int diff = sum - target_sum;
            if (diff < 0) {
                diff = -diff;
            }
            if (best_diff < 0 || diff < best_diff) {
                best_diff = diff;
                best_r = r;
                best_c = c;
            }

            if (sum == target_sum) {
                int j = 0;
                int rem = window_w;

                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                    vint32m1_t col_acc = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int i = 0; i < window_h; ++i) {
                        const int *row_ptr = matrix + (r + i) * cols + c + j;
                        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                        col_acc = __riscv_vadd_vv_i32m1(col_acc, v, vl);
                    }

                    __riscv_vse32_v_i32m1((int32_t *)(col_profile + j), col_acc, vl);
                    j += (int)vl;
                    rem -= (int)vl;
                }

                *hit_row = r;
                *hit_col = c;
                return 1;
            }
        }
    }

    {
        int j = 0;
        int rem = window_w;

        while (rem > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
            vint32m1_t col_acc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int i = 0; i < window_h; ++i) {
                const int *row_ptr = matrix + (best_r + i) * cols + best_c + j;
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                col_acc = __riscv_vadd_vv_i32m1(col_acc, v, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(col_profile + j), col_acc, vl);
            j += (int)vl;
            rem -= (int)vl;
        }
    }

    *hit_row = best_r;
    *hit_col = best_c;
    return 0;
}
