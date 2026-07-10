/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6513
 * Dataset record id: teacher::codenet_1ba3cc43815b5253_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1ba3cc43815b5253_variant_a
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
int count_strided_target_ways(const int *data, int n, int stride, int target, int max_pick, int *dp) {
    int width, total_cells, i, pick, sum;
    int result = 0;

    if (!data || !dp || n <= 0 || stride <= 0 || target < 0 || max_pick <= 0) {
        return 0;
    }

    width = target + 1;
    total_cells = (max_pick + 1) * width;
    for (i = 0; i < total_cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0 || v > target) {
            continue;
        }

        for (pick = max_pick - 1; pick >= 0; --pick) {
            int *prev = dp + pick * width;
            int *next = dp + (pick + 1) * width;

            for (sum = 0; sum + v <= target; ++sum) {
                int ways = prev[sum];
                if (ways == 0) {
                    continue;
                }
                if (next[sum + v] > 2147483647 - ways) {
                    next[sum + v] = 2147483647;
                } else {
                    next[sum + v] += ways;
                }
            }
        }
    }

    for (pick = 1; pick <= max_pick; ++pick) {
        int ways = dp[pick * width + target];
        if (ways == 0) {
            continue;
        }
        if (result > 2147483647 - ways) {
            return 2147483647;
        }
        result += ways;
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_target_ways(const int *data, int n, int stride, int target, int max_pick, int *dp)
{
    int width, total_cells, i, pick, sum;
    int result = 0;

    if (!data || !dp || n <= 0 || stride <= 0 || target < 0 || max_pick <= 0) {
        return 0;
    }

    width = target + 1;
    total_cells = (max_pick + 1) * width;
    i = 0;
    while (i < total_cells) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dp + i), vz, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (i = 0; i < n; i += stride) {
        int v = data[i];
        int limit;
        if (v < 0 || v > target) {
            continue;
        }

        limit = target - v;
        for (pick = max_pick - 1; pick >= 0; --pick) {
            int *prev = dp + pick * width;
            int *next = dp + (pick + 1) * width;

            sum = 0;
            while (sum <= limit) {
                int remaining = limit - sum + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev + sum), vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(next + sum + v), vl);
                vint32m1_t vout = __riscv_vsadd_vv_i32m1(vnext, vprev, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next + sum + v), vout, vl);
                sum += (int)vl;
            }
        }
    }

    for (pick = 1; pick <= max_pick; ++pick) {
        int ways = dp[pick * width + target];
        if (ways == 0) {
            continue;
        }
        if (result > 2147483647 - ways) {
            return 2147483647;
        }
        result += ways;
    }

    return result;
}
