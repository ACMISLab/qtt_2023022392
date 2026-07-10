/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0334
 * Dataset record id: teacher::codenet_033a5384af08c654_variant_a::grounded_direct_v1
 * sample_id: codenet_033a5384af08c654_variant_a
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
long long count_strided_subset_sums(const int *data, int n, int stride, int pick_count, int max_sum, int *dp) {
    if (data == 0 || dp == 0 || n <= 0 || stride <= 0 || pick_count <= 0 || max_sum < 0) {
        return 0;
    }

    int width = max_sum + 1;
    int cells = (pick_count + 1) * width;
    for (int i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if (v < 0 || v > max_sum) {
            continue;
        }

        for (int k = pick_count - 1; k >= 0; --k) {
            int *prev = dp + k * width;
            int *next = dp + (k + 1) * width;
            for (int s = max_sum - v; s >= 0; --s) {
                int ways = prev[s];
                if (ways == 0) {
                    continue;
                }
                next[s + v] += ways;
            }
        }
    }

    long long score = 0;
    int *last = dp + pick_count * width;
    for (int s = 0; s <= max_sum; ++s) {
        int ways = last[s];
        if (ways == 0) {
            continue;
        }
        if ((s & 1) == 0) {
            score += ways;
        } else {
            score += ways / 2;
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_subset_sums(const int *data, int n, int stride, int pick_count, int max_sum, int *dp)
{
    if (data == 0 || dp == 0 || n <= 0 || stride <= 0 || pick_count <= 0 || max_sum < 0) {
        return 0;
    }

    int width = max_sum + 1;
    int cells = (pick_count + 1) * width;
    for (int i = 0; i < cells;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        __riscv_vse32_v_i32m1((int32_t *)(dp + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int i = 0; i < n; i += stride) {
        int v = data[i];
        if ((unsigned)v > (unsigned)max_sum) {
            continue;
        }

        for (int k = pick_count - 1; k >= 0; --k) {
            int *prev = dp + k * width;
            int *next = dp + (k + 1) * width + v;
            int span = max_sum - v + 1;

            for (int s = 0; s < span;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - s));
                vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(prev + s), vl);
                vint32m1_t vn = __riscv_vle32_v_i32m1((const int32_t *)(next + s), vl);
                vn = __riscv_vadd_vv_i32m1(vn, vp, vl);
                __riscv_vse32_v_i32m1((int32_t *)(next + s), vn, vl);
                s += (int)vl;
            }
        }
    }

    long long score = 0;
    int *last = dp + pick_count * width;
    for (int s = 0; s <= max_sum; ++s) {
        int ways = last[s];
        if (ways == 0) {
            continue;
        }
        if ((s & 1) == 0) {
            score += (long long)ways;
        } else {
            score += (long long)(ways / 2);
        }
    }

    return score;
}
