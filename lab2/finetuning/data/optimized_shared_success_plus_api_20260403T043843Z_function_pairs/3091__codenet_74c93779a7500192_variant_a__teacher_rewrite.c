/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3091
 * Dataset record id: teacher::codenet_74c93779a7500192_variant_a::grounded_direct_v1
 * sample_id: codenet_74c93779a7500192_variant_a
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
long long count_strided_k_sum(const int *arr, int n, int stride, int k, int target) {
    if (arr == 0 || n <= 0 || stride <= 0 || target < 0 || k < 0) {
        return 0;
    }
    if (k == 0) {
        return target == 0 ? 1 : 0;
    }
    if (k > n) {
        return 0;
    }

    int width = target + 1;
    int rows = k + 1;
    long long dp[rows * width];

    for (int i = 0; i < rows * width; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = *(arr + i * stride);
        if (v <= 0 || v > target) {
            continue;
        }

        for (int used = k - 1; used >= 0; --used) {
            int from = used * width;
            int to = (used + 1) * width;
            for (int s = target - v; s >= 0; --s) {
                long long ways = dp[from + s];
                if (ways != 0) {
                    dp[to + s + v] += ways;
                }
            }
        }
    }

    return dp[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_k_sum(const int *arr, int n, int stride, int k, int target)
{
    if (arr == 0 || n <= 0 || stride <= 0 || target < 0 || k < 0) {
        return 0;
    }
    if (k == 0) {
        return target == 0 ? 1 : 0;
    }
    if (k > n) {
        return 0;
    }

    int width = target + 1;
    int rows = k + 1;
    long long dp[rows * width];

    int total = rows * width;
    int z = 0;
    while (z < total) {
        size_t vl = __riscv_vsetvl_e64m1((size_t)(total - z));
        vint64m1_t zeros = __riscv_vmv_v_x_i64m1(0, vl);
        __riscv_vse64_v_i64m1((int64_t *)(dp + z), zeros, vl);
        z += (int)vl;
    }
    dp[0] = 1;

    for (int i = 0; i < n; ++i) {
        int v = *(arr + i * stride);
        if (v <= 0 || v > target) {
            continue;
        }

        int limit = target - v + 1;
        for (int used = k - 1; used >= 0; --used) {
            int from = used * width;
            int to = (used + 1) * width;
            const int64_t *src = (const int64_t *)(dp + from);
            int64_t *dst = (int64_t *)(dp + to + v);

            int s = 0;
            while (s < limit) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(limit - s));
                vint64m1_t ways = __riscv_vle64_v_i64m1(src + s, vl);
                vint64m1_t oldv = __riscv_vle64_v_i64m1(dst + s, vl);
                vint64m1_t sum = __riscv_vadd_vv_i64m1(oldv, ways, vl);
                __riscv_vse64_v_i64m1(dst + s, sum, vl);
                s += (int)vl;
            }
        }
    }

    return dp[k * width + target];
}
