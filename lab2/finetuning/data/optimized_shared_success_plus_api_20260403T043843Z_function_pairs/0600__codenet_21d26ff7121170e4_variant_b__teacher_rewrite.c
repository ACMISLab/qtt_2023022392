/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0600
 * Dataset record id: teacher::codenet_21d26ff7121170e4_variant_b::profile_specialized_v1
 * sample_id: codenet_21d26ff7121170e4_variant_b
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
int count_distinct_digit_sum_ways(int n, int s) {
    if (n <= 0 || n > 10 || s < 0) return 0;

    int min_sum = n * (n - 1) / 2;
    int max_sum = n * (19 - n) / 2;
    if (s < min_sum || s > max_sum) return 0;

    int dp[11][s + 1];
    int row = 0;
    while (row <= 10) {
        int col = 0;
        while (col <= s) {
            dp[row][col] = 0;
            col++;
        }
        row++;
    }
    dp[0][0] = 1;

    int digit = 0;
    while (digit < 10) {
        int used = n;
        while (used >= 1) {
            int sum = s;
            while (sum >= digit) {
                dp[used][sum] += dp[used - 1][sum - digit];
                sum--;
            }
            used--;
        }
        digit++;
    }

    return dp[n][s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_distinct_digit_sum_ways(int n, int s)
{
    if (n <= 0 || n > 10 || s < 0) return 0;

    int min_sum = n * (n - 1) / 2;
    int max_sum = n * (19 - n) / 2;
    if (s < min_sum || s > max_sum) return 0;

    int dp[11][s + 1];

    int row = 0;
    while (row <= 10) {
        int col = 0;
        while (col <= s) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(s + 1 - col));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dp[row][col], vzero, vl);
            col += (int)vl;
        }
        row++;
    }

    dp[0][0] = 1;

    int digit = 0;
    while (digit < 10) {
        int used = n;
        while (used >= 1) {
            int len = s - digit + 1;
            if (len > 0) {
                int off = 0;
                while (off < len) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                    vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)&dp[used][digit + off], vl);
                    vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)&dp[used - 1][off], vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                    __riscv_vse32_v_i32m1((int32_t *)&dp[used][digit + off], vsum, vl);
                    off += (int)vl;
                }
            }
            used--;
        }
        digit++;
    }

    return dp[n][s];
}
