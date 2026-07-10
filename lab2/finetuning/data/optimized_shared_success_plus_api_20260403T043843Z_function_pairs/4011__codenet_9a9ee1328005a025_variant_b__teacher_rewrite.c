/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4011
 * Dataset record id: teacher::codenet_9a9ee1328005a025_variant_b::grounded_direct_v1
 * sample_id: codenet_9a9ee1328005a025_variant_b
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
int count_distinct_sum_combinations(int element_count, int sum, int range_max, int rows, int cols, int dp[rows][cols]) {
    if (element_count < 0 || sum < 0 || range_max < 0) {
        return 0;
    }
    if (rows <= element_count || cols <= sum) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dp[i][j] = 0;
        }
    }

    dp[0][0] = 1;
    int upper = range_max < sum ? range_max : sum;

    for (int value = 1; value <= upper; ++value) {
        for (int used = element_count; used >= 1; --used) {
            int *curr_row = dp[used];
            int *prev_row = dp[used - 1];
            for (int s = sum; s >= value; --s) {
                curr_row[s] += prev_row[s - value];
            }
        }
    }

    return dp[element_count][sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_distinct_sum_combinations(int element_count, int sum, int range_max, int rows, int cols, int dp[rows][cols]) {
    if (element_count < 0 || sum < 0 || range_max < 0) {
        return 0;
    }
    if (rows <= element_count || cols <= sum) {
        return 0;
    }

    for (int i = 0; i < rows; ++i) {
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m2((size_t)(cols - j));
            vint32m2_t vz = __riscv_vmv_v_x_i32m2(0, vl);
            __riscv_vse32_v_i32m2((int32_t *)(dp[i] + j), vz, vl);
            j += (int)vl;
        }
    }

    dp[0][0] = 1;
    int upper = range_max < sum ? range_max : sum;

    for (int value = 1; value <= upper; ++value) {
        for (int used = element_count; used >= 1; --used) {
            int *curr_row = dp[used];
            int *prev_row = dp[used - 1];
            int s = value;
            while (s <= sum) {
                size_t vl = __riscv_vsetvl_e32m2((size_t)(sum - s + 1));
                vint32m2_t vcurr = __riscv_vle32_v_i32m2((const int32_t *)(curr_row + s), vl);
                vint32m2_t vprev = __riscv_vle32_v_i32m2((const int32_t *)(prev_row + (s - value)), vl);
                vint32m2_t vout = __riscv_vadd_vv_i32m2(vcurr, vprev, vl);
                __riscv_vse32_v_i32m2((int32_t *)(curr_row + s), vout, vl);
                s += (int)vl;
            }
        }
    }

    return dp[element_count][sum];
}
