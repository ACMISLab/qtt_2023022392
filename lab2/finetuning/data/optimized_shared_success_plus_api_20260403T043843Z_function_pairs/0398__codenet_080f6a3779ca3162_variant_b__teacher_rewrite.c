/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0398
 * Dataset record id: teacher::codenet_080f6a3779ca3162_variant_b::grounded_direct_v1
 * sample_id: codenet_080f6a3779ca3162_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: vec1d_int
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
long long count_increasing_sum_ways(int picks, int target, int start_value, int value_cap, long long *dp, int dp_rows, int dp_cols) {
    if (!dp || picks < 0 || target < 0 || start_value < 0 || value_cap <= start_value) {
        return -1;
    }
    if (dp_rows < picks + 1 || dp_cols < target + 1) {
        return -1;
    }

    for (int r = 0; r < dp_rows; ++r) {
        int base = r * dp_cols;
        for (int c = 0; c < dp_cols; ++c) {
            dp[base + c] = 0;
        }
    }

    dp[0] = 1;

    int upper = value_cap;
    if (upper > target) {
        upper = target;
    }

    for (int v = start_value; v < upper; ++v) {
        for (int used = picks; used >= 1; --used) {
            int curr_row = used * dp_cols;
            int prev_row = (used - 1) * dp_cols;
            for (int sum = target; sum >= v; --sum) {
                dp[curr_row + sum] += dp[prev_row + (sum - v)];
            }
        }
    }

    return dp[picks * dp_cols + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_increasing_sum_ways(int picks, int target, int start_value, int value_cap, long long *dp, int dp_rows, int dp_cols)
{
    if (!dp || picks < 0 || target < 0 || start_value < 0 || value_cap <= start_value) {
        return -1;
    }
    if (dp_rows < picks + 1 || dp_cols < target + 1) {
        return -1;
    }

    size_t total = (size_t)dp_rows * (size_t)dp_cols;
    for (size_t i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e64m1(total - i);
        vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(void *)(dp + i), vz, vl);
        i += vl;
    }

    dp[0] = 1;

    int upper = value_cap;
    if (upper > target) {
        upper = target;
    }

    for (int v = start_value; v < upper; ++v) {
        for (int used = picks; used >= 1; --used) {
            int curr_row = used * dp_cols;
            int prev_row = (used - 1) * dp_cols;
            int sum = target;

            while (sum >= v) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(sum - v + 1));
                int chunk_start = sum - (int)vl + 1;

                vint64m1_t curr = __riscv_vle64_v_i64m1(
                    (const int64_t *)(const void *)(dp + curr_row + chunk_start), vl);
                vint64m1_t prev = __riscv_vle64_v_i64m1(
                    (const int64_t *)(const void *)(dp + prev_row + chunk_start - v), vl);
                vint64m1_t updated = __riscv_vadd_vv_i64m1(curr, prev, vl);
                __riscv_vse64_v_i64m1((int64_t *)(void *)(dp + curr_row + chunk_start), updated, vl);

                sum = chunk_start - 1;
            }
        }
    }

    return dp[picks * dp_cols + target];
}
