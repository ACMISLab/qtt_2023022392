/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3683
 * Dataset record id: teacher::codenet_8d132f0c8cf673de_variant_b::grounded_direct_v1
 * sample_id: codenet_8d132f0c8cf673de_variant_b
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
int count_unique_digit_sum_ways(int target_sum, int picks) {
    int dp[11][91];

    if (picks < 0 || picks > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    for (int i = 0; i <= 10; ++i) {
        for (int s = 0; s <= 90; ++s) {
            dp[i][s] = 0;
        }
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int used = picks; used >= 1; --used) {
            for (int sum = target_sum; sum >= digit; --sum) {
                dp[used][sum] += dp[used - 1][sum - digit];
            }
        }
    }

    return dp[picks][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_unique_digit_sum_ways(int target_sum, int picks)
{
    int dp[11][91];

    if (picks < 0 || picks > 10 || target_sum < 0 || target_sum > 90) {
        return 0;
    }

    int32_t *dp_flat = (int32_t *)&dp[0][0];
    int remaining = 11 * 91;
    int idx = 0;
    while (idx < remaining) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(remaining - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp_flat + idx, vz, vl);
        idx += (int)vl;
    }

    dp[0][0] = 1;

    for (int digit = 0; digit <= 9; ++digit) {
        for (int used = picks; used >= 1; --used) {
            int span = target_sum - digit + 1;
            int32_t *curr = (int32_t *)&dp[used][digit];
            const int32_t *prev = (const int32_t *)&dp[used - 1][0];
            int off = 0;
            while (off < span) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                __riscv_vse32_v_i32m1(curr, vout, vl);
                curr += vl;
                prev += vl;
                off += (int)vl;
            }
        }
    }

    return dp[picks][target_sum];
}
