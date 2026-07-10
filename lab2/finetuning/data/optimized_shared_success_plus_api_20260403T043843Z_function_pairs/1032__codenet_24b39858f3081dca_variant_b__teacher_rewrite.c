/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1032
 * Dataset record id: teacher::codenet_24b39858f3081dca_variant_b::grounded_direct_v1
 * sample_id: codenet_24b39858f3081dca_variant_b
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
long long sum_search_neighborhood_2d(const int *matrix, int rows, int cols, int searchX, int radius, int *found_col_by_row)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    long long total = 0;
    int r = 0;

    while (r < rows) {
        int left = 0;
        int right = cols;
        int pos = -1;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int cur = matrix[r * cols + mid];
            if (cur < searchX) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        if (left < cols && matrix[r * cols + left] == searchX) {
            pos = left;
        }

        if (found_col_by_row != 0) {
            found_col_by_row[r] = pos;
        }

        if (pos >= 0) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = pos - radius;
            int c1 = pos + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int rr = r0;
            while (rr <= r1) {
                int cc = c0;
                while (cc <= c1) {
                    total += matrix[rr * cols + cc];
                    cc++;
                }
                rr++;
            }
        }

        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long sum_search_neighborhood_2d(const int *matrix, int rows, int cols, int searchX, int radius, int *found_col_by_row)
{
    if (matrix == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    if (radius < 0) {
        radius = 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)cols);
    vint64m2_t vtotal = __riscv_vmv_v_x_i64m2(0, vlmax);
    int r = 0;

    while (r < rows) {
        int left = 0;
        int right = cols;
        int pos = -1;

        while (left < right) {
            int mid = left + (right - left) / 2;
            int cur = matrix[r * cols + mid];
            if (cur < searchX) {
                left = mid + 1;
            } else {
                right = mid;
            }
        }

        if (left < cols && matrix[r * cols + left] == searchX) {
            pos = left;
        }

        if (found_col_by_row != 0) {
            found_col_by_row[r] = pos;
        }

        if (pos >= 0) {
            int r0 = r - radius;
            int r1 = r + radius;
            int c0 = pos - radius;
            int c1 = pos + radius;

            if (r0 < 0) r0 = 0;
            if (c0 < 0) c0 = 0;
            if (r1 >= rows) r1 = rows - 1;
            if (c1 >= cols) c1 = cols - 1;

            int rr = r0;
            while (rr <= r1) {
                const int *row_ptr = matrix + rr * cols + c0;
                int remaining = c1 - c0 + 1;
                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)row_ptr, vl);
                    vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
                    __riscv_vsetvl_e64m2(vl);
                    vtotal = __riscv_vadd_vv_i64m2(vtotal, v64, vl);
                    row_ptr += (int)vl;
                    remaining -= (int)vl;
                }
                rr++;
            }
        }

        r++;
    }

    __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vtotal, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
