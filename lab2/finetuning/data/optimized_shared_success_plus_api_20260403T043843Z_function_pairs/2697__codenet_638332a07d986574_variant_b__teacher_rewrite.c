/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2697
 * Dataset record id: teacher::codenet_638332a07d986574_variant_b::grounded_direct_v1
 * sample_id: codenet_638332a07d986574_variant_b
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
long long binary_guided_neighborhood_accumulate(const int *grid, int rows, int cols, int target, int radius, int *match_col_per_row)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    long long total = 0;
    int r = 0;

    while (r < rows) {
        int low = 0;
        int high = cols - 1;
        int found_col = -1;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            int value = grid[r * cols + mid];

            if (value < target) {
                low = mid + 1;
            } else if (value > target) {
                high = mid - 1;
            } else {
                found_col = mid;
                break;
            }
        }

        if (match_col_per_row != 0) {
            match_col_per_row[r] = found_col;
        }

        int center_col = found_col;
        if (center_col < 0) {
            center_col = (low < cols) ? low : (cols - 1);
        }

        int rr = r - radius;
        if (rr < 0) {
            rr = 0;
        }
        int rr_end = r + radius;
        if (rr_end >= rows) {
            rr_end = rows - 1;
        }

        while (rr <= rr_end) {
            int cc = center_col - radius;
            if (cc < 0) {
                cc = 0;
            }
            int cc_end = center_col + radius;
            if (cc_end >= cols) {
                cc_end = cols - 1;
            }

            while (cc <= cc_end) {
                total += grid[rr * cols + cc];
                cc++;
            }

            rr++;
        }

        r++;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long binary_guided_neighborhood_accumulate(const int *grid, int rows, int cols, int target, int radius, int *match_col_per_row)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int r = 0;

    while (r < rows) {
        int low = 0;
        int high = cols - 1;
        int found_col = -1;

        while (low <= high) {
            int mid = low + (high - low) / 2;
            int value = grid[r * cols + mid];

            if (value < target) {
                low = mid + 1;
            } else if (value > target) {
                high = mid - 1;
            } else {
                found_col = mid;
                break;
            }
        }

        if (match_col_per_row != 0) {
            match_col_per_row[r] = found_col;
        }

        int center_col = found_col;
        if (center_col < 0) {
            center_col = (low < cols) ? low : (cols - 1);
        }

        int rr = r - radius;
        if (rr < 0) {
            rr = 0;
        }
        int rr_end = r + radius;
        if (rr_end >= rows) {
            rr_end = rows - 1;
        }

        while (rr <= rr_end) {
            int cc = center_col - radius;
            if (cc < 0) {
                cc = 0;
            }
            int cc_end = center_col + radius;
            if (cc_end >= cols) {
                cc_end = cols - 1;
            }

            int span = cc_end - cc + 1;
            int offset = 0;
            const int32_t *row_base = (const int32_t *)(grid + rr * cols + cc);
            while (offset < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - offset));
                vint32m1_t v = __riscv_vle32_v_i32m1(row_base + offset, vl);
                vint64m2_t vw = __riscv_vwcvt_x_x_v_i64m2(v, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);
                offset += (int)vl;
            }

            rr++;
        }

        r++;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, (size_t)1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);

    long long total = 0;
    __riscv_vse64_v_i64m1((int64_t *)&total, vsum, (size_t)1);
    return total;
}
