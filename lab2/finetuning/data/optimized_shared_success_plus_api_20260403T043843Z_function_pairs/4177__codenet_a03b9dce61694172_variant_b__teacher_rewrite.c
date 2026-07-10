/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4177
 * Dataset record id: teacher::codenet_a03b9dce61694172_variant_b::grounded_direct_v1
 * sample_id: codenet_a03b9dce61694172_variant_b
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
int count_strict_increasing_digit_sums(int target, int length) {
    if (length < 0 || length > 10 || target < 0 || target > 90) {
        return 0;
    }

    int dp[11][91];
    for (int r = 0; r <= length; ++r) {
        for (int c = 0; c <= target; ++c) {
            dp[r][c] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_used = length < (digit + 1) ? length : (digit + 1);
        for (int used = max_used; used >= 1; --used) {
            for (int sum = target; sum >= digit; --sum) {
                dp[used][sum] += dp[used - 1][sum - digit];
            }
        }
    }

    return dp[length][target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_increasing_digit_sums(int target, int length)
{
    if (length < 0 || length > 10 || target < 0 || target > 90) {
        return 0;
    }

    int dp[11][91];

    for (int r = 0; r <= length; ++r) {
        int c = 0;
        while (c <= target) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp[r] + c), vz, vl);
            c += (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        int max_used = length < (digit + 1) ? length : (digit + 1);
        for (int used = max_used; used >= 1; --used) {
            int span = target - digit + 1;
            if (span <= 0) {
                continue;
            }

            int *dst = dp[used] + digit;
            int *src = dp[used - 1];

            int i = 0;
            while (i < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - i));
                vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dst + i), vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
                vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vsrc, 0, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1_m(m, (int32_t *)(dst + i), vsum, vl);
                i += (int)vl;
            }
        }
    }

    return dp[length][target];
}
