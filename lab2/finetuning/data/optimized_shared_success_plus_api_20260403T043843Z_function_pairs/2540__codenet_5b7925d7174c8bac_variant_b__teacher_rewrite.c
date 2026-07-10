/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2540
 * Dataset record id: teacher::codenet_5b7925d7174c8bac_variant_b::grounded_direct_v1
 * sample_id: codenet_5b7925d7174c8bac_variant_b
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
int count_increasing_digit_sums(int picks, int target, int min_digit, int dp[picks + 1][target + 1]) {
    if (picks < 0 || target < 0 || min_digit < 0 || min_digit > 9) {
        return 0;
    }

    for (int k = 0; k <= picks; ++k) {
        for (int s = 0; s <= target; ++s) {
            dp[k][s] = 0;
        }
    }

    dp[0][0] = 1;

    for (int d = min_digit; d <= 9; ++d) {
        for (int k = picks; k >= 1; --k) {
            for (int s = target; s >= d; --s) {
                dp[k][s] += dp[k - 1][s - d];
            }
        }
    }

    return dp[picks][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_sums(int picks, int target, int min_digit, int dp[picks + 1][target + 1])
{
    if (picks < 0 || target < 0 || min_digit < 0 || min_digit > 9) {
        return 0;
    }

    for (int k = 0; k <= picks; ++k) {
        int *row = dp[k];
        size_t remaining = (size_t)target + 1;
        size_t offset = 0;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m4(remaining);
            vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4(row + offset, vz, vl);
            offset += vl;
            remaining -= vl;
        }
    }

    dp[0][0] = 1;

    for (int d = min_digit; d <= 9; ++d) {
        if (d > target) {
            break;
        }
        for (int k = picks; k >= 1; --k) {
            int *dst = dp[k];
            int *src = dp[k - 1];
            size_t remaining = (size_t)(target - d) + 1;
            size_t offset = 0;
            int *dstp = dst + d;
            const int *srcp = src;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m4(remaining);
                vint32m4_t vdst = __riscv_vle32_v_i32m4(dstp + offset, vl);
                vint32m4_t vsrc = __riscv_vle32_v_i32m4(srcp + offset, vl);
                vint32m4_t vsum = __riscv_vadd_vv_i32m4(vdst, vsrc, vl);
                __riscv_vse32_v_i32m4(dstp + offset, vsum, vl);
                offset += vl;
                remaining -= vl;
            }
        }
    }

    return dp[picks][target];
}
