/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6876
 * Dataset record id: teacher::codenet_7104b852b66aca91_variant_a::grounded_direct_v1
 * sample_id: codenet_7104b852b66aca91_variant_a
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
int count_digit_sum_variants(int length, int target_sum, int min_digit_exclusive, const unsigned char *blocked) {
    if (length < 0 || length > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }
    if (min_digit_exclusive < 0) {
        min_digit_exclusive = 0;
    }
    if (min_digit_exclusive >= 9) {
        return (length == 0 && target_sum == 0) ? 1 : 0;
    }

    int dp[10 * 46];
    for (int i = 0; i < 10 * 46; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int digit = min_digit_exclusive + 1; digit <= 9; ++digit) {
        if (blocked != 0 && blocked[digit] != 0) {
            continue;
        }
        for (int k = length; k >= 1; --k) {
            int *row = dp + k * 46;
            int *prev = dp + (k - 1) * 46;
            for (int s = target_sum; s >= digit; --s) {
                row[s] += prev[s - digit];
            }
        }
    }

    return dp[length * 46 + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_sum_variants(int length, int target_sum, int min_digit_exclusive, const unsigned char *blocked)
{
    if (length < 0 || length > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }
    if (min_digit_exclusive < 0) {
        min_digit_exclusive = 0;
    }
    if (min_digit_exclusive >= 9) {
        return (length == 0 && target_sum == 0) ? 1 : 0;
    }

    int dp[10 * 46];
    for (int i = 0; i < 10 * 46; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(10 * 46 - i));
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vse32_v_i32m4(dp + i, vz, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int digit = min_digit_exclusive + 1; digit <= 9; ++digit) {
        if (blocked != 0 && blocked[digit] != 0) {
            continue;
        }
        for (int k = length; k >= 1; --k) {
            int *row = dp + k * 46;
            int *prev = dp + (k - 1) * 46;
            int span = target_sum - digit + 1;
            if (span <= 0) {
                continue;
            }

            for (int off = 0; off < span; ) {
                size_t vl = __riscv_vsetvl_e32m4((size_t)(span - off));
                vint32m4_t vr = __riscv_vle32_v_i32m4(row + digit + off, vl);
                vint32m4_t vp = __riscv_vle32_v_i32m4(prev + off, vl);
                vint32m4_t vs = __riscv_vadd_vv_i32m4(vr, vp, vl);
                __riscv_vse32_v_i32m4(row + digit + off, vs, vl);
                off += (int)vl;
            }
        }
    }

    return dp[length * 46 + target_sum];
}
