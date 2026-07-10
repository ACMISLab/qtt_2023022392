/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6842
 * Dataset record id: teacher::codenet_6332d692271e4e0a_variant_a::grounded_direct_v1
 * sample_id: codenet_6332d692271e4e0a_variant_a
 * split: val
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
int count_increasing_digit_subseq_sum(const int *data, int length, int stride, int picks, int target_sum) {
    if (data == 0 || length <= 0 || stride <= 0 || picks <= 0 || picks > 16 || target_sum < 0 || target_sum > 512) {
        return 0;
    }

    int dp[17][11][513];
    for (int c = 0; c <= picks; ++c) {
        for (int last = 0; last <= 10; ++last) {
            for (int s = 0; s <= target_sum; ++s) {
                dp[c][last][s] = 0;
            }
        }
    }

    dp[0][0][0] = 1; /* last digit = -1 (sentinel) */

    for (int i = 0; i < length; i += stride) {
        int v = data[i];
        if (v < 0 || v > 9 || v > target_sum) {
            continue;
        }

        for (int c = picks - 1; c >= 0; --c) {
            for (int prev_idx = 0; prev_idx <= 9; ++prev_idx) {
                int prev_digit = prev_idx - 1;
                if (v <= prev_digit) {
                    continue;
                }

                for (int s = 0; s <= target_sum - v; ++s) {
                    int ways = dp[c][prev_idx][s];
                    if (ways != 0) {
                        dp[c + 1][v + 1][s + v] += ways;
                    }
                }
            }
        }
    }

    int ans = 0;
    for (int last_idx = 1; last_idx <= 10; ++last_idx) {
        ans += dp[picks][last_idx][target_sum];
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_subseq_sum(const int *data, int length, int stride, int picks, int target_sum)
{
    if (data == 0 || length <= 0 || stride <= 0 || picks <= 0 || picks > 16 || target_sum < 0 || target_sum > 512) {
        return 0;
    }

    int dp[17][11][513];
    for (int c = 0; c <= picks; ++c) {
        for (int last = 0; last <= 10; ++last) {
            for (int s = 0; s <= target_sum; ++s) {
                dp[c][last][s] = 0;
            }
        }
    }

    dp[0][0][0] = 1;

    for (int i = 0; i < length; i += stride) {
        int v = data[i];
        if (v < 0 || v > 9 || v > target_sum) {
            continue;
        }

        for (int c = picks - 1; c >= 0; --c) {
            for (int prev_idx = 0; prev_idx <= 9; ++prev_idx) {
                int prev_digit = prev_idx - 1;
                if (v <= prev_digit) {
                    continue;
                }

                int max_s = target_sum - v;
                for (int s = 0; s <= max_s; ) {
                    size_t vls = __riscv_vsetvl_e32m1((size_t)(max_s - s + 1));
                    const int *src = &dp[c][prev_idx][s];
                    int *dst = &dp[c + 1][v + 1][s + v];
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1(src, vls);
                    vint32m1_t vdst = __riscv_vle32_v_i32m1(dst, vls);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vls);
                    __riscv_vse32_v_i32m1(dst, vsum, vls);
                    s += (int)vls;
                }
            }
        }
    }

    int ans = 0;
    for (int last_idx = 1; last_idx <= 10; ++last_idx) {
        ans += dp[picks][last_idx][target_sum];
    }
    return ans;
}
