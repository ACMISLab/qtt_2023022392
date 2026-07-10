/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5461
 * Dataset record id: teacher::codenet_d92d419874d236ba_variant_b::grounded_direct_v1
 * sample_id: codenet_d92d419874d236ba_variant_b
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
long long count_neighborhood_combinations(const int *grid, int rows, int cols, int picks, int target)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int total_cells = rows * cols;
    if (picks > total_cells) {
        return 0;
    }

    int neighborhood_sum[rows * cols];
    int count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int local = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = grid + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    local += row_ptr[cc];
                }
            }
            neighborhood_sum[count++] = local;
        }
    }

    long long dp[picks + 1][target + 1];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int i = 0; i < count; ++i) {
        int v = neighborhood_sum[i];
        if (v < 0 || v > target) {
            continue;
        }
        for (int k = picks - 1; k >= 0; --k) {
            for (int s = 0; s + v <= target; ++s) {
                if (dp[k][s] != 0) {
                    dp[k + 1][s + v] += dp[k][s];
                }
            }
        }
    }

    return dp[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_neighborhood_combinations(const int *grid, int rows, int cols, int picks, int target)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || picks < 0 || target < 0) {
        return 0;
    }

    int total_cells = rows * cols;
    if (picks > total_cells) {
        return 0;
    }

    int neighborhood_sum[rows * cols];
    int count = 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int local = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const int *row_ptr = grid + rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    local += row_ptr[cc];
                }
            }
            neighborhood_sum[count++] = local;
        }
    }

    int64_t dp[picks + 1][target + 1];
    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int i = 0; i < count; ++i) {
        int v = neighborhood_sum[i];
        if (v < 0 || v > target) {
            continue;
        }

        int span = target - v + 1;
        for (int k = picks - 1; k >= 0; --k) {
            const int64_t *src = &dp[k][0];
            int64_t *dst = &dp[k + 1][v];
            int s = 0;
            while (s < span) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(span - s));
                vint64m2_t vsrc = __riscv_vle64_v_i64m2(src + s, vl);
                vint64m2_t vdst = __riscv_vle64_v_i64m2(dst + s, vl);
                vdst = __riscv_vadd_vv_i64m2(vdst, vsrc, vl);
                __riscv_vse64_v_i64m2(dst + s, vdst, vl);
                s += (int)vl;
            }
        }
    }

    return (long long)dp[picks][target];
}
