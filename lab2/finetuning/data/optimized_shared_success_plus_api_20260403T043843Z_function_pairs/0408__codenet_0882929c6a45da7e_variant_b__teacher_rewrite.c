/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0408
 * Dataset record id: teacher::codenet_0882929c6a45da7e_variant_b::grounded_direct_v1
 * sample_id: codenet_0882929c6a45da7e_variant_b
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
unsigned long long count_increasing_sum_patterns(int min_value, int max_value, int pick_count, int target_sum,
                                                 unsigned long long dp[pick_count + 1][target_sum + 1]) {
    if (min_value > max_value || pick_count < 0 || target_sum < 0) {
        return 0ULL;
    }

    for (int d = 0; d <= pick_count; ++d) {
        for (int s = 0; s <= target_sum; ++s) {
            dp[d][s] = 0ULL;
        }
    }
    dp[0][0] = 1ULL;

    for (int v = min_value; v <= max_value; ++v) {
        for (int d = pick_count; d >= 1; --d) {
            for (int s = target_sum; s >= v; --s) {
                dp[d][s] += dp[d - 1][s - v];
            }
        }
    }

    return dp[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_increasing_sum_patterns(int min_value, int max_value, int pick_count, int target_sum, unsigned long long dp[pick_count + 1][target_sum + 1])
{
    if (min_value > max_value || pick_count < 0 || target_sum < 0) {
        return 0ULL;
    }

    size_t row_len = (size_t)target_sum + 1;
    for (int d = 0; d <= pick_count; ++d) {
        size_t offset = 0;
        while (offset < row_len) {
            size_t vl = __riscv_vsetvl_e64m1(row_len - offset);
            vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)&dp[d][offset], zeros, vl);
            offset += vl;
        }
    }
    dp[0][0] = 1ULL;

    for (int v = min_value; v <= max_value; ++v) {
        if (v > target_sum) {
            continue;
        }
        for (int d = pick_count; d >= 1; --d) {
            if (v < 0) {
                for (int s = target_sum; s >= v; --s) {
                    dp[d][s] += dp[d - 1][s - v];
                }
                continue;
            }

            size_t span = (size_t)(target_sum - v + 1);
            size_t offset = 0;
            while (offset < span) {
                size_t vl = __riscv_vsetvl_e64m1(span - offset);
                size_t dst_col = (size_t)v + offset;
                vint64m1_t dst = __riscv_vle64_v_i64m1((const int64_t *)&dp[d][dst_col], vl);
                vint64m1_t src = __riscv_vle64_v_i64m1((const int64_t *)&dp[d - 1][offset], vl);
                vint64m1_t sum = __riscv_vadd_vv_i64m1(dst, src, vl);
                __riscv_vse64_v_i64m1((int64_t *)&dp[d][dst_col], sum, vl);
                offset += vl;
            }
        }
    }

    return dp[pick_count][target_sum];
}
