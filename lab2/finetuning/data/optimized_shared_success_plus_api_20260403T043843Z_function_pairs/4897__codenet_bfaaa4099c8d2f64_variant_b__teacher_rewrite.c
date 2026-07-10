/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4897
 * Dataset record id: teacher::codenet_bfaaa4099c8d2f64_variant_b::grounded_direct_v1
 * sample_id: codenet_bfaaa4099c8d2f64_variant_b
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
int count_increasing_digit_combinations(int pick_count, int target_sum, int dp[11][91]) {
    if (pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    for (int i = 0; i <= pick_count; ++i) {
        for (int s = 0; s <= target_sum; ++s) {
            dp[i][s] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_used = pick_count < (digit + 1) ? pick_count : (digit + 1);
        for (int used = max_used; used >= 1; --used) {
            for (int s = target_sum; s >= digit; --s) {
                dp[used][s] += dp[used - 1][s - digit];
            }
        }
    }

    return dp[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_combinations(int pick_count, int target_sum, int dp[11][91]) {
    if (pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    for (int i = 0; i <= pick_count; ++i) {
        int *row = &dp[i][0];
        int remaining = target_sum + 1;
        int offset = 0;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + offset), vz, vl);
            offset += (int)vl;
            remaining -= (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int len = target_sum - digit + 1;
        if (len <= 0) {
            continue;
        }
        int max_used = pick_count < (digit + 1) ? pick_count : (digit + 1);
        for (int used = max_used; used >= 1; --used) {
            int *dst_base = &dp[used][digit];
            int *src_base = &dp[used - 1][0];
            int offset = 0;
            while (offset < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - offset));
                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst_base + offset), vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src_base + offset), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst_base + offset), vsum, vl);
                offset += (int)vl;
            }
        }
    }

    return dp[pick_count][target_sum];
}
