/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5939
 * Dataset record id: teacher::codenet_fe2559fd30df0999_simple_seed::grounded_direct_v1
 * sample_id: codenet_fe2559fd30df0999_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int count_target_ways(const int *nums, int n, int dp[][21]) {
    dp[0][nums[0]] = 1;
    for (int j = 0; j < n - 1; j++) {
        for (int i = 0; i < 21; i++) {
            if (i + nums[j + 1] <= 20)
                dp[j + 1][i + nums[j + 1]] += dp[j][i];
            if (i - nums[j + 1] >= 0)
                dp[j + 1][i - nums[j + 1]] += dp[j][i];
        }
    }
    return dp[n - 2][nums[n - 1]];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_target_ways(const int *nums, int n, int dp[][21])
{
    dp[0][nums[0]] = 1;

    for (int j = 0; j < n - 1; j++) {
        int v = nums[j + 1];
        long long vll = (long long)v;

        const int32_t *prev = (const int32_t *)(dp[j]);
        int32_t *next = (int32_t *)(dp[j + 1]);

        long long startA_ll = vll;
        if (startA_ll < 0) startA_ll = 0;
        if (startA_ll > 20) startA_ll = 21;
        long long endA_ll = 20 + vll;
        if (endA_ll < 0) endA_ll = -1;
        if (endA_ll > 20) endA_ll = 20;

        int startA = (int)startA_ll;
        int endA = (int)endA_ll;

        for (int k = startA; k <= endA; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(endA - k + 1));
            vint32m1_t src = __riscv_vle32_v_i32m1(prev + (k - v), vl);
            vint32m1_t dst = __riscv_vle32_v_i32m1(next + k, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(dst, src, vl);
            __riscv_vse32_v_i32m1(next + k, sum, vl);
            k += (int)vl;
        }

        long long startB_ll = -vll;
        if (startB_ll < 0) startB_ll = 0;
        if (startB_ll > 20) startB_ll = 21;
        long long endB_ll = 20 - vll;
        if (endB_ll < 0) endB_ll = -1;
        if (endB_ll > 20) endB_ll = 20;

        int startB = (int)startB_ll;
        int endB = (int)endB_ll;

        for (int k = startB; k <= endB; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(endB - k + 1));
            vint32m1_t src = __riscv_vle32_v_i32m1(prev + (k + v), vl);
            vint32m1_t dst = __riscv_vle32_v_i32m1(next + k, vl);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(dst, src, vl);
            __riscv_vse32_v_i32m1(next + k, sum, vl);
            k += (int)vl;
        }
    }

    return dp[n - 2][nums[n - 1]];
}
