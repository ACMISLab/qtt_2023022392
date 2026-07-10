/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3516
 * Dataset record id: teacher::codenet_863aacd6cf9b8f0c_variant_b::grounded_direct_v1
 * sample_id: codenet_863aacd6cf9b8f0c_variant_b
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
int count_digit_sum_combinations_blocked(int target_sum, int picks, int dp[10][46]) {
    for (int r = 0; r < 10; ++r) {
        for (int c = 0; c < 46; ++c) {
            dp[r][c] = 0;
        }
    }

    if (picks < 0 || picks > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    dp[0][0] = 1;

    for (int block = 1; block <= 9; block += 3) {
        int block_end = block + 2;
        if (block_end > 9) {
            block_end = 9;
        }

        for (int digit = block; digit <= block_end; ++digit) {
            for (int used = picks; used >= 1; --used) {
                for (int sum = target_sum; sum >= digit; --sum) {
                    dp[used][sum] += dp[used - 1][sum - digit];
                }
            }
        }
    }

    return dp[picks][target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_sum_combinations_blocked(int target_sum, int picks, int dp[10][46]) {
    for (int r = 0; r < 10; ++r) {
        int c = 0;
        while (c < 46) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(46 - c));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(&dp[r][c], vz, vl);
            c += (int)vl;
        }
    }

    if (picks < 0 || picks > 9 || target_sum < 0 || target_sum > 45) {
        return 0;
    }

    dp[0][0] = 1;

    for (int block = 1; block <= 9; block += 3) {
        int block_end = block + 2;
        if (block_end > 9) {
            block_end = 9;
        }

        for (int digit = block; digit <= block_end; ++digit) {
            int span = target_sum - digit + 1;
            if (span <= 0) {
                continue;
            }

            for (int used = picks; used >= 1; --used) {
                int pos = 0;
                while (pos < span) {
                    size_t vl = __riscv_vsetvl_e32m8((size_t)(span - pos));
                    vint32m8_t vdst = __riscv_vle32_v_i32m8(&dp[used][digit + pos], vl);
                    vint32m8_t vsrc = __riscv_vle32_v_i32m8(&dp[used - 1][pos], vl);
                    vint32m8_t vsum = __riscv_vadd_vv_i32m8(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m8(&dp[used][digit + pos], vsum, vl);
                    pos += (int)vl;
                }
            }
        }
    }

    return dp[picks][target_sum];
}
