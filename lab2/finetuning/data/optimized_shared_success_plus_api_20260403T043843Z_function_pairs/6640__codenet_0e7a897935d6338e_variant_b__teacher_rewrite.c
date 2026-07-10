/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6640
 * Dataset record id: teacher::codenet_0e7a897935d6338e_variant_b::grounded_direct_v1
 * sample_id: codenet_0e7a897935d6338e_variant_b
 * split: val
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
long long rotated_matrix_pivot_neighborhood_sum(const int *matrix, int rows, int cols, int *pivot_cols, long long *row_sums)
{
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total_sum = 0;
    int r = 0;

    while (r < rows) {
        const int *row_ptr = matrix + r * cols;
        int left = 0;
        int right = cols - 1;

        while (left < right) {
            int mid = left + (right - left) / 2;
            if (row_ptr[mid] <= row_ptr[right]) {
                right = mid;
            } else {
                left = mid + 1;
            }
        }

        int pivot_col = left;
        if (pivot_cols) {
            pivot_cols[r] = pivot_col;
        }

        long long local_sum = 0;
        int rr = r - 1;
        while (rr <= r + 1) {
            if (rr >= 0 && rr < rows) {
                const int *nbr_row = matrix + rr * cols;
                int cc = pivot_col - 1;
                while (cc <= pivot_col + 1) {
                    if (cc >= 0 && cc < cols) {
                        int weight = (rr == r && cc == pivot_col) ? 2 : 1;
                        local_sum += (long long)nbr_row[cc] * weight;
                    }
                    cc++;
                }
            }
            rr++;
        }

        if (row_sums) {
            row_sums[r] = local_sum;
        }
        total_sum += local_sum;
        r++;
    }

    return total_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long rotated_matrix_pivot_neighborhood_sum(const int *matrix, int rows, int cols, int *pivot_cols, long long *row_sums)
{
    if (!matrix || rows <= 0 || cols <= 0) {
        return 0;
    }

    long long total_sum = 0;
    int r = 0;

    while (r < rows) {
        const int *row_ptr = matrix + r * cols;
        int left = 0;
        int right = cols - 1;

        while (left < right) {
            int mid = left + (right - left) / 2;
            if (row_ptr[mid] <= row_ptr[right]) {
                right = mid;
            } else {
                left = mid + 1;
            }
        }

        int pivot_col = left;
        if (pivot_cols) {
            pivot_cols[r] = pivot_col;
        }

        long long local_sum = 0;
        int rr = r - 1;
        while (rr <= r + 1) {
            if (rr >= 0 && rr < rows) {
                const int *nbr_row = matrix + rr * cols;
                int lo = pivot_col - 1;
                if (lo < 0) {
                    lo = 0;
                }
                int hi = pivot_col + 1;
                if (hi >= cols) {
                    hi = cols - 1;
                }

                int count = hi - lo + 1;
                if (count > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                    vint32m1_t v32 = __riscv_vle32_v_i32m1((const int32_t *)(nbr_row + lo), vl);
                    vint64m2_t v64 = __riscv_vwmul_vx_i64m2(v32, 1, vl);

                    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(v64, vzero, vl);

                    int64_t reduced[1];
                    __riscv_vse64_v_i64m1(reduced, vred, 1);
                    local_sum += (long long)reduced[0];
                    if (rr == r) {
                        local_sum += (long long)nbr_row[pivot_col];
                    }
                }
            }
            rr++;
        }

        if (row_sums) {
            row_sums[r] = local_sum;
        }
        total_sum += local_sum;
        r++;
    }

    return total_sum;
}
