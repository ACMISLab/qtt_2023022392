/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3130
 * Dataset record id: teacher::codenet_762c021026b8e803_variant_b::grounded_direct_v1
 * sample_id: codenet_762c021026b8e803_variant_b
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
long long build_digit_sum_heatmap(int target, int max_depth, const int weight[10][10]) {
    if (target < 0 || target > 400 || max_depth <= 0 || max_depth > 40) {
        return 0;
    }

    long long dp[41][401];
    for (int d = 0; d <= max_depth; ++d) {
        for (int s = 0; s <= target; ++s) {
            dp[d][s] = 0;
        }
    }
    dp[0][0] = 1;

    for (int d = 0; d < max_depth; ++d) {
        for (int s = 0; s <= target; ++s) {
            long long cur = dp[d][s];
            if (cur == 0) {
                continue;
            }
            for (int digit = 0; digit <= 9; ++digit) {
                int next_sum = s + digit;
                if (next_sum > target) {
                    break;
                }
                int row = (d + digit) % 10;
                int factor = ((weight[row][digit] % 4) + 4) % 4 + 1;
                dp[d + 1][next_sum] += cur * (long long)factor;
            }
        }
    }

    long long total_paths = 0;
    for (int d = 1; d <= max_depth; ++d) {
        total_paths += dp[d][target];
    }

    long long neighborhood_gain = 0;
    for (int r = 1; r < 9; ++r) {
        for (int c = 1; c < 9; ++c) {
            int around = weight[r - 1][c] + weight[r + 1][c] + weight[r][c - 1] + weight[r][c + 1];
            if (around > weight[r][c]) {
                neighborhood_gain += (long long)(around - weight[r][c]);
            }
        }
    }

    return total_paths + neighborhood_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_digit_sum_heatmap(int target, int max_depth, const int weight[10][10])
{
    if (target < 0 || target > 400 || max_depth <= 0 || max_depth > 40) {
        return 0;
    }

    long long dp[41][401];
    for (int d = 0; d <= max_depth; ++d) {
        int s = 0;
        while (s <= target) {
            size_t vl = __riscv_vsetvl_e64m4((size_t)(target - s + 1));
            vint64m4_t vz = __riscv_vmv_v_x_i64m4(0, vl);
            __riscv_vse64_v_i64m4((int64_t *)&dp[d][s], vz, vl);
            s += (int)vl;
        }
    }
    dp[0][0] = 1;

    for (int d = 0; d < max_depth; ++d) {
        const long long *cur_row = dp[d];
        long long *next_row = dp[d + 1];

        for (int digit = 0; digit <= 9; ++digit) {
            if (digit > target) {
                break;
            }
            int row = (d + digit) % 10;
            int factor = ((weight[row][digit] % 4) + 4) % 4 + 1;
            int limit = target - digit;

            int s = 0;
            while (s <= limit) {
                size_t vl = __riscv_vsetvl_e64m4((size_t)(limit - s + 1));
                vint64m4_t vcur = __riscv_vle64_v_i64m4((const int64_t *)&cur_row[s], vl);
                vint64m4_t vscaled = __riscv_vmul_vx_i64m4(vcur, (int64_t)factor, vl);

                vint64m4_t vdst = __riscv_vle64_v_i64m4((const int64_t *)&next_row[s + digit], vl);
                vdst = __riscv_vadd_vv_i64m4(vdst, vscaled, vl);
                __riscv_vse64_v_i64m4((int64_t *)&next_row[s + digit], vdst, vl);

                s += (int)vl;
            }
        }
    }

    long long total_paths = 0;
    for (int d = 1; d <= max_depth; ++d) {
        total_paths += dp[d][target];
    }

    long long neighborhood_gain = 0;
    for (int r = 1; r < 9; ++r) {
        for (int c = 1; c < 9; ++c) {
            int around = weight[r - 1][c] + weight[r + 1][c] + weight[r][c - 1] + weight[r][c + 1];
            if (around > weight[r][c]) {
                neighborhood_gain += (long long)(around - weight[r][c]);
            }
        }
    }

    return total_paths + neighborhood_gain;
}
