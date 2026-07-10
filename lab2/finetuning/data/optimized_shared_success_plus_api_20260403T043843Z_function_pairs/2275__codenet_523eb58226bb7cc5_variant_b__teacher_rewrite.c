/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2275
 * Dataset record id: teacher::codenet_523eb58226bb7cc5_variant_b::grounded_direct_v1
 * sample_id: codenet_523eb58226bb7cc5_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int successor_window_sum_2d(int rows, int cols, const int matrix[rows][cols], int target, int *succ_row, int *succ_col) {
    int r, c;
    int found = 0;
    int best_r = -1, best_c = -1, best_val = 0;
    int sum = 0;

    if (succ_row == 0 || succ_col == 0) {
        return 0;
    }
    *succ_row = -1;
    *succ_col = -1;

    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return 0;
    }

    r = 0;
    c = cols - 1;
    while (r < rows && c >= 0) {
        int v = matrix[r][c];
        if (v > target) {
            if (!found || v < best_val || (v == best_val && (r < best_r || (r == best_r && c < best_c)))) {
                found = 1;
                best_val = v;
                best_r = r;
                best_c = c;
            }
            c--;
        } else {
            r++;
        }
    }

    if (!found) {
        return 0;
    }

    *succ_row = best_r;
    *succ_col = best_c;

    r = best_r - 1;
    while (r <= best_r + 1) {
        if (r >= 0 && r < rows) {
            c = best_c - 1;
            while (c <= best_c + 1) {
                if (c >= 0 && c < cols) {
                    sum += matrix[r][c];
                }
                c++;
            }
        }
        r++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int successor_window_sum_2d(int rows, int cols, const int matrix[rows][cols], int target, int *succ_row, int *succ_col)
{
    if (succ_row == 0 || succ_col == 0) {
        return 0;
    }
    *succ_row = -1;
    *succ_col = -1;

    if (rows <= 0 || cols <= 0 || matrix == 0) {
        return 0;
    }

    int found = 0;
    int best_r = -1, best_c = -1, best_val = 0;

    int r = 0;
    int c = cols - 1;
    while (r < rows && c >= 0) {
        int v = matrix[r][c];
        if (v > target) {
            if (!found || v < best_val || (v == best_val && (r < best_r || (r == best_r && c < best_c)))) {
                found = 1;
                best_val = v;
                best_r = r;
                best_c = c;
            }
            --c;
        } else {
            ++r;
        }
    }

    if (!found) {
        return 0;
    }

    *succ_row = best_r;
    *succ_col = best_c;

    int left = best_c - 1;
    int right = best_c + 1;
    if (left < 0) {
        left = 0;
    }
    if (right >= cols) {
        right = cols - 1;
    }

    int count = right - left + 1;
    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

    for (int rr = best_r - 1; rr <= best_r + 1; ++rr) {
        if ((unsigned)rr < (unsigned)rows) {
            vint32m1_t vec = __riscv_vle32_v_i32m1((const int32_t *)(&matrix[rr][left]), vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vec, vl);
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, __riscv_vmv_v_x_i32m1(0, vl), vl);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
