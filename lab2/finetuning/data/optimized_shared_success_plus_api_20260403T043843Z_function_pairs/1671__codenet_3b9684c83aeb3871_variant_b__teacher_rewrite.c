/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1671
 * Dataset record id: teacher::codenet_3b9684c83aeb3871_variant_b::grounded_direct_v1
 * sample_id: codenet_3b9684c83aeb3871_variant_b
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
int count_strict_sum_combinations(int s, int n, int min_val, int max_val) {
    if (n < 1 || max_val < min_val || s < 0) return 0;
    if (s < min_val * n || s > max_val * n) return 0;
    if (n == 1) return (s >= min_val && s <= max_val) ? 1 : 0;

    int dp[n + 1][s + 1];
    for (int row = 0; row <= n; ++row) {
        for (int col = 0; col <= s; ++col) {
            dp[row][col] = 0;
        }
    }
    dp[0][0] = 1;

    for (int value = min_val; value <= max_val; ++value) {
        for (int used = n; used >= 1; --used) {
            for (int sum = s; sum >= value; --sum) {
                dp[used][sum] += dp[used - 1][sum - value];
            }
        }
    }

    return dp[n][s];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strict_sum_combinations(int s, int n, int min_val, int max_val)
{
    if (n < 1 || max_val < min_val || s < 0) return 0;
    if (s < min_val * n || s > max_val * n) return 0;
    if (n == 1) return (s >= min_val && s <= max_val) ? 1 : 0;

    int rows = n + 1;
    int cols = s + 1;
    int total = rows * cols;
    int dp[rows * cols];

    int idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + idx, vz, vl);
        idx += (int)vl;
    }
    dp[0] = 1;

    for (int value = min_val; value <= max_val && value <= s; ++value) {
        for (int used = n; used >= 1; --used) {
            int *dst = dp + used * cols + value;
            int *src = dp + (used - 1) * cols;
            size_t remaining = (size_t)(cols - value);

            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dst, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src, vl);
                vint32m1_t vout = __riscv_vadd_vv_i32m1(vdst, vsrc, vl);
                __riscv_vse32_v_i32m1(dst, vout, vl);
                dst += (int)vl;
                src += (int)vl;
                remaining -= vl;
            }
        }
    }

    return dp[n * cols + s];
}
