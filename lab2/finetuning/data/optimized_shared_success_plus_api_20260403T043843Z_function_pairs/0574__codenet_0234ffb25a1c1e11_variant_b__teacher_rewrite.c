/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0574
 * Dataset record id: teacher::codenet_0234ffb25a1c1e11_variant_b::whitelist_strict_v1
 * sample_id: codenet_0234ffb25a1c1e11_variant_b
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
int accumulate_tail_neighborhood(const int *matrix, int rows, int cols, int stride, int *out_scores) {
    if (!matrix || !out_scores || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    int non_zero_rows = 0;

    while (r < rows) {
        const int *row_ptr = matrix + r * stride;
        int end_col = cols - 1;

        while (end_col >= 0 && row_ptr[end_col] == 0) {
            end_col--;
        }

        int top = (r > 0) ? (r - 1) : r;
        int bottom = (r + 1 < rows) ? (r + 1) : r;
        int left;
        int right;

        if (end_col < 0) {
            left = 0;
            right = (cols < 3) ? (cols - 1) : 2;
        } else {
            left = end_col - 2;
            if (left < 0) {
                left = 0;
            }
            right = end_col;
            if (right >= cols) {
                right = cols - 1;
            }
            non_zero_rows++;
        }

        int sum = 0;
        int rr = top;
        while (rr <= bottom) {
            const int *nbr_row = matrix + rr * stride;
            int cc = left;
            while (cc <= right) {
                sum += nbr_row[cc];
                cc++;
            }
            rr++;
        }

        out_scores[r] = sum;
        r++;
    }

    return non_zero_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_tail_neighborhood(const int *matrix, int rows, int cols, int stride, int *out_scores)
{
    if (!matrix || !out_scores || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int r = 0;
    int non_zero_rows = 0;

    while (r < rows) {
        const int *row_ptr = matrix + r * stride;
        int end_col = cols - 1;

        while (end_col >= 0 && row_ptr[end_col] == 0) {
            end_col--;
        }

        int top = (r > 0) ? (r - 1) : r;
        int bottom = (r + 1 < rows) ? (r + 1) : r;
        int left;
        int right;

        if (end_col < 0) {
            left = 0;
            right = (cols < 3) ? (cols - 1) : 2;
        } else {
            left = end_col - 2;
            if (left < 0) {
                left = 0;
            }
            right = end_col;
            if (right >= cols) {
                right = cols - 1;
            }
            non_zero_rows++;
        }

        int sum = 0;
        int count = right - left + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);
        int rr = top;
        while (rr <= bottom) {
            const int *nbr_row = matrix + rr * stride;
            vint32m1_t vals = __riscv_vle32_v_i32m1(nbr_row + left, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vals, vl);
            rr++;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vl);
        sum = __riscv_vmv_x_s_i32m1_i32(vred);

        out_scores[r] = sum;
        r++;
    }

    return non_zero_rows;
}
