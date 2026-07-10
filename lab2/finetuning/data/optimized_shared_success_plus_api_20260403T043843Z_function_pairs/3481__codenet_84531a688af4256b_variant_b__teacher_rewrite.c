/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3481
 * Dataset record id: teacher::codenet_84531a688af4256b_variant_b::grounded_direct_v1
 * sample_id: codenet_84531a688af4256b_variant_b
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
unsigned long long count_digit_sum_ways(int min_digit, int pick_count, int target_sum, unsigned long long dp[11][256]) {
    if (min_digit < 0) {
        min_digit = 0;
    }
    if (min_digit > 9 || pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 255) {
        return 0ULL;
    }

    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 255; ++c) {
            dp[r][c] = 0ULL;
        }
    }

    dp[0][0] = 1ULL;

    for (int digit = min_digit; digit < 10; ++digit) {
        if (digit > target_sum) {
            break;
        }

        int available = digit - min_digit + 1;
        int max_picks = pick_count < available ? pick_count : available;

        for (int used = max_picks; used >= 1; --used) {
            for (int sum = target_sum; sum >= digit; --sum) {
                dp[used][sum] += dp[used - 1][sum - digit];
            }
        }
    }

    return dp[pick_count][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long count_digit_sum_ways(int min_digit, int pick_count, int target_sum, unsigned long long dp[11][256]) {
    if (min_digit < 0) {
        min_digit = 0;
    }
    if (min_digit > 9 || pick_count < 0 || pick_count > 10 || target_sum < 0 || target_sum > 255) {
        return 0ULL;
    }

    for (int r = 0; r <= 10; ++r) {
        int c = 0;
        while (c < 256) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(256 - c));
            vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
            __riscv_vse64_v_i64m1((int64_t *)&dp[r][c], vz, vl);
            c += (int)vl;
        }
    }

    dp[0][0] = 1ULL;

    for (int digit = min_digit; digit < 10; ++digit) {
        if (digit > target_sum) {
            break;
        }

        int available = digit - min_digit + 1;
        int max_picks = pick_count < available ? pick_count : available;

        for (int used = max_picks; used >= 1; --used) {
            unsigned long long *dst = dp[used];
            unsigned long long *src = dp[used - 1];
            int sum_hi = target_sum;

            while (sum_hi >= digit) {
                int remaining = sum_hi - digit + 1;
                size_t vl = __riscv_vsetvl_e64m1((size_t)remaining);
                int block_lo = sum_hi - (int)vl + 1;

                vint64m1_t vdst = __riscv_vle64_v_i64m1((const int64_t *)&dst[block_lo], vl);
                vint64m1_t vsrc = __riscv_vle64_v_i64m1((const int64_t *)&src[block_lo - digit], vl);
                vint64m1_t vout = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1((int64_t *)&dst[block_lo], vout, vl);

                sum_hi = block_lo - 1;
            }
        }
    }

    return dp[pick_count][target_sum];
}
