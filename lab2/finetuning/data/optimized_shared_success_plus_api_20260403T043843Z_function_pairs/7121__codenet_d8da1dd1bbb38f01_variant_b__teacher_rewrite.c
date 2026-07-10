/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7121
 * Dataset record id: teacher::codenet_d8da1dd1bbb38f01_variant_b::grounded_direct_v1
 * sample_id: codenet_d8da1dd1bbb38f01_variant_b
 * split: val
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
int count_increasing_digit_sums(int n, int s, int minimum, int dp[11][256]) {
    if (n < 0 || s < 0) {
        return 0;
    }
    if (n > 10) {
        n = 10;
    }
    if (s > 255) {
        s = 255;
    }
    if (minimum < 0) {
        minimum = 0;
    }
    if (minimum > 9) {
        minimum = 10;
    }

    for (int r = 0; r <= 10; ++r) {
        for (int c = 0; c <= 255; ++c) {
            dp[r][c] = 0;
        }
    }

    dp[0][0] = 1;

    for (int value = minimum; value < 10; ++value) {
        for (int used = n - 1; used >= 0; --used) {
            int *curr_row = dp[used];
            int *next_row = dp[used + 1];
            for (int sum = 0; sum + value <= s; ++sum) {
                if (curr_row[sum] != 0) {
                    next_row[sum + value] += curr_row[sum];
                }
            }
        }
    }

    return dp[n][s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_sums(int n, int s, int minimum, int dp[11][256]) {
    if (n < 0 || s < 0) {
        return 0;
    }
    if (n > 10) {
        n = 10;
    }
    if (s > 255) {
        s = 255;
    }
    if (minimum < 0) {
        minimum = 0;
    }
    if (minimum > 9) {
        minimum = 10;
    }

    for (int r = 0; r <= 10; ++r) {
        int c = 0;
        while (c < 256) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(256 - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp[r] + c), vzero, vl);
            c += (int)vl;
        }
    }

    dp[0][0] = 1;

    for (int value = minimum; value < 10; ++value) {
        for (int used = n - 1; used >= 0; --used) {
            int *curr_row = dp[used];
            int *next_row = dp[used + 1];
            int len = s - value + 1;
            if (len <= 0) {
                continue;
            }

            int offset = 0;
            while (offset < len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - offset));
                vint32m1_t vcurr = __riscv_vle32_v_i32m1((const int32_t *)(curr_row + offset), vl);
                vint32m1_t vnext =
                    __riscv_vle32_v_i32m1((const int32_t *)(next_row + value + offset), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vnext, vcurr, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next_row + value + offset), vsum, vl);
                offset += (int)vl;
            }
        }
    }

    return dp[n][s];
}
