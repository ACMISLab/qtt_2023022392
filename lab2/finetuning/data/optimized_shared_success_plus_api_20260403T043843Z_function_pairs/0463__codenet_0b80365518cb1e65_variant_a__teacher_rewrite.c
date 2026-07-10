/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0463
 * Dataset record id: teacher::codenet_0b80365518cb1e65_variant_a::grounded_direct_v1
 * sample_id: codenet_0b80365518cb1e65_variant_a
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
int count_strided_sum_combinations(const int *values, int length, int pick_count, int target_sum, int stride, int *workspace) {
    if (!values || !workspace || length <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    int width = target_sum + 1;
    for (int k = 0; k <= pick_count; ++k) {
        int *row = workspace + k * width;
        for (int s = 0; s <= target_sum; ++s) {
            row[s] = 0;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < length; i += stride) {
        int v = values[i];
        if (v < 0 || v > target_sum) {
            continue;
        }

        for (int picked = pick_count - 1; picked >= 0; --picked) {
            int *curr = workspace + picked * width;
            int *next = curr + width;
            for (int s = target_sum - v; s >= 0; --s) {
                int ways = curr[s];
                if (ways != 0) {
                    next[s + v] += ways;
                }
            }
        }
    }

    return workspace[pick_count * width + target_sum];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_sum_combinations(const int *values, int length, int pick_count, int target_sum,
                                  int stride, int *workspace)
{
    if (!values || !workspace || length <= 0 || pick_count < 0 || target_sum < 0 || stride <= 0) {
        return 0;
    }

    const int width = target_sum + 1;

    for (int k = 0; k <= pick_count; ++k) {
        int *row = workspace + (size_t)k * (size_t)width;
        for (int s = 0; s <= target_sum; ++s) {
            row[s] = 0;
        }
    }
    workspace[0] = 1;

    for (int i = 0; i < length; i += stride) {
        const int v = values[i];
        if (v < 0 || v > target_sum) {
            continue;
        }

        const int limit = target_sum - v;
        const int len = limit + 1;

        for (int picked = pick_count - 1; picked >= 0; --picked) {
            int *curr = workspace + (size_t)picked * (size_t)width;
            int *next = curr + width;

            int s = 0;
            while (s < len) {
                const size_t vl = __riscv_vsetvl_e32m1((size_t)(len - s));

                const vint32m1_t ways = __riscv_vle32_v_i32m1(curr + s, vl);
                vint32m1_t acc = __riscv_vle32_v_i32m1(next + s + v, vl);
                acc = __riscv_vadd_vv_i32m1(acc, ways, vl);
                __riscv_vse32_v_i32m1(next + s + v, acc, vl);

                s += (int)vl;
            }
        }
    }

    return workspace[(size_t)pick_count * (size_t)width + (size_t)target_sum];
}
