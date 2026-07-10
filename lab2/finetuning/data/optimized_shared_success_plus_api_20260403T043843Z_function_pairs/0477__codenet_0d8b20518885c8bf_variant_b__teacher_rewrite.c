/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0477
 * Dataset record id: teacher::codenet_0d8b20518885c8bf_variant_b::grounded_direct_v1
 * sample_id: codenet_0d8b20518885c8bf_variant_b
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
long long count_block_increasing_digit_sums(const int *grid, int rows, int cols, int stride,
                                            int block_rows, int block_cols, int picks, int target) {
    if (!grid || rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_rows <= 0 || block_cols <= 0) return 0;
    if (picks < 0 || picks > 10 || target < 0 || target > 90) return 0;

    long long total_count = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) c_end = cols;

            int present[10];
            for (int i = 0; i < 10; ++i) present[i] = 0;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int v = grid[r * stride + c];
                    if (v >= 0 && v <= 9) present[v] = 1;
                }
            }

            long long dp[11][91];
            for (int k = 0; k <= 10; ++k) {
                for (int s = 0; s <= 90; ++s) {
                    dp[k][s] = 0;
                }
            }
            dp[0][0] = 1;

            for (int digit = 0; digit <= 9; ++digit) {
                if (!present[digit]) continue;

                for (int k = picks - 1; k >= 0; --k) {
                    for (int s = target - digit; s >= 0; --s) {
                        long long ways = dp[k][s];
                        if (ways != 0) {
                            dp[k + 1][s + digit] += ways;
                        }
                    }
                }
            }

            total_count += dp[picks][target];
        }
    }

    return total_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_block_increasing_digit_sums(const int *grid, int rows, int cols, int stride, int block_rows, int block_cols, int picks, int target)
{
    if (!grid || rows <= 0 || cols <= 0 || stride < cols) return 0;
    if (block_rows <= 0 || block_cols <= 0) return 0;
    if (picks < 0 || picks > 10 || target < 0 || target > 90) return 0;
    if (picks == 0) {
        if (target != 0) return 0;
        long long rblocks = (long long)(rows + block_rows - 1) / (long long)block_rows;
        long long cblocks = (long long)(cols + block_cols - 1) / (long long)block_cols;
        return rblocks * cblocks;
    }

    long long total_count = 0;

    for (int br = 0; br < rows; br += block_rows) {
        int r_end = br + block_rows;
        if (r_end > rows) r_end = rows;

        for (int bc = 0; bc < cols; bc += block_cols) {
            int c_end = bc + block_cols;
            if (c_end > cols) c_end = cols;

            int present[10];
            for (int i = 0; i < 10; ++i) present[i] = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row_ptr = grid + r * stride;
                for (int c = bc; c < c_end; ++c) {
                    int v = row_ptr[c];
                    if ((unsigned)v <= 9u) present[v] = 1;
                }
            }

            int64_t dp[11][91];
            int64_t *dp_flat = &dp[0][0];
            int dp_remain = 11 * 91;
            while (dp_remain > 0) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)dp_remain);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1(dp_flat, vzero, vl);
                dp_flat += (int)vl;
                dp_remain -= (int)vl;
            }

            dp[0][0] = 1;

            for (int digit = 0; digit <= 9; ++digit) {
                if (!present[digit]) continue;

                int limit = target - digit;
                if (limit < 0) continue;

                for (int k = picks - 1; k >= 0; --k) {
                    int64_t *src = &dp[k][0];
                    int64_t *dst = &dp[k + 1][digit];
                    int remain = limit + 1;
                    int offset = 0;

                    while (remain > 0) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)remain);
                        vint64m1_t vsrc = __riscv_vle64_v_i64m1(src + offset, vl);
                        vint64m1_t vdst = __riscv_vle64_v_i64m1(dst + offset, vl);
                        vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                        __riscv_vse64_v_i64m1(dst + offset, vsum, vl);
                        offset += (int)vl;
                        remain -= (int)vl;
                    }
                }
            }

            total_count += (long long)dp[picks][target];
        }
    }

    return total_count;
}
