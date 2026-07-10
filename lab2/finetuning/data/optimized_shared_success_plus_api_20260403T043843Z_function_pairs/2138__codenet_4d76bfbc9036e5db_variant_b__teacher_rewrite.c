/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2138
 * Dataset record id: teacher::codenet_4d76bfbc9036e5db_variant_b::grounded_direct_v1
 * sample_id: codenet_4d76bfbc9036e5db_variant_b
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
int locate_threshold_block(const int *matrix, int rows, int cols, int block_h, int block_w, long long target_sum)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }
    if (target_sum <= 0) {
        return 0;
    }

    int max_row = rows - 1;
    int upper = (max_row > 0) ? 1 : 0;

    while (upper < max_row) {
        long long energy = 0;
        int r = 0;
        while (r <= upper) {
            int c = 0;
            int base = r * cols;
            while (c < cols) {
                long long v = matrix[base + c];
                energy += v * v;
                c++;
            }
            r++;
        }
        if (energy >= target_sum) {
            break;
        }
        int next = upper * 2;
        if (next <= upper || next > max_row) {
            upper = max_row;
        } else {
            upper = next;
        }
    }

    long long upper_energy = 0;
    int ur = 0;
    while (ur <= upper) {
        int uc = 0;
        int base = ur * cols;
        while (uc < cols) {
            long long v = matrix[base + uc];
            upper_energy += v * v;
            uc++;
        }
        ur++;
    }

    int anchor_row;
    if (upper_energy < target_sum) {
        anchor_row = max_row;
    } else {
        int left = upper / 2;
        int right = upper;
        while (left < right) {
            int mid = left + (right - left) / 2;
            long long mid_energy = 0;
            int r = 0;
            while (r <= mid) {
                int c = 0;
                int base = r * cols;
                while (c < cols) {
                    long long v = matrix[base + c];
                    mid_energy += v * v;
                    c++;
                }
                r++;
            }
            if (mid_energy >= target_sum) {
                right = mid;
            } else {
                left = mid + 1;
            }
        }
        anchor_row = left;
    }

    int row_start = anchor_row - block_h + 1;
    if (row_start < 0) {
        row_start = 0;
    }
    int row_end = anchor_row;
    if (row_end > rows - block_h) {
        row_end = rows - block_h;
    }
    if (row_start > row_end) {
        row_start = 0;
        row_end = rows - block_h;
    }

    int best_index = -1;
    long long best_sum = 0;
    int have_best = 0;

    int br = row_start;
    while (br <= row_end) {
        int bc = 0;
        while (bc <= cols - block_w) {
            long long block_sum = 0;
            int rr = 0;
            while (rr < block_h) {
                int cc = 0;
                int base = (br + rr) * cols + bc;
                while (cc < block_w) {
                    block_sum += matrix[base + cc];
                    cc++;
                }
                rr++;
            }

            if (block_sum >= target_sum) {
                return br * cols + bc;
            }
            if (!have_best || block_sum > best_sum) {
                best_sum = block_sum;
                best_index = br * cols + bc;
                have_best = 1;
            }
            bc++;
        }
        br++;
    }

    return best_index;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int locate_threshold_block(const int *matrix, int rows, int cols, int block_h, int block_w, long long target_sum)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        return -1;
    }
    if (block_h > rows || block_w > cols) {
        return -1;
    }
    if (target_sum <= 0) {
        return 0;
    }

    long long cumulative_energy = 0;
    int anchor_row = rows - 1;
    size_t vlmax_cols = __riscv_vsetvl_e32m1((size_t)cols);

    for (int r = 0; r < rows; ++r) {
        const int32_t *row = (const int32_t *)(matrix + r * cols);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_cols);

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
            vint64m2_t sq = __riscv_vwmul_vv_i64m2(v, v, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, sq, vl);
            c += (int)vl;
        }

        vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, vlmax_cols);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero, vlmax_cols);
        cumulative_energy += (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

        if (cumulative_energy >= target_sum) {
            anchor_row = r;
            break;
        }
    }

    int row_start = anchor_row - block_h + 1;
    if (row_start < 0) {
        row_start = 0;
    }
    int row_end = anchor_row;
    if (row_end > rows - block_h) {
        row_end = rows - block_h;
    }
    if (row_start > row_end) {
        row_start = 0;
        row_end = rows - block_h;
    }

    int best_index = -1;
    long long best_sum = 0;
    int have_best = 0;

    int br = row_start;
    while (br <= row_end) {
        int bc = 0;
        while (bc <= cols - block_w) {
            size_t vlmax_block = __riscv_vsetvl_e32m1((size_t)block_w);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax_block);

            for (int rr = 0; rr < block_h; ++rr) {
                const int32_t *row = (const int32_t *)(matrix + (br + rr) * cols + bc);
                int cc = 0;
                while (cc < block_w) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - cc));
                    vint32m1_t v = __riscv_vle32_v_i32m1(row + cc, vl);
                    vint64m2_t v64 = __riscv_vwmul_vx_i64m2(v, 1, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, v64, vl);
                    cc += (int)vl;
                }
            }

            vint64m1_t v_zero = __riscv_vmv_v_x_i64m1(0, vlmax_block);
            vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_zero, vlmax_block);
            long long block_sum = (long long)__riscv_vmv_x_s_i64m1_i64(v_sum);

            if (block_sum >= target_sum) {
                return br * cols + bc;
            }
            if (!have_best || block_sum > best_sum) {
                best_sum = block_sum;
                best_index = br * cols + bc;
                have_best = 1;
            }
            bc++;
        }
        br++;
    }

    return best_index;
}
