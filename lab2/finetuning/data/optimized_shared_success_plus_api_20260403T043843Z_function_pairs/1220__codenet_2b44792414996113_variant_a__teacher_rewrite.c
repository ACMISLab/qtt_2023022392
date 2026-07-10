/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1220
 * Dataset record id: teacher::codenet_2b44792414996113_variant_a::grounded_direct_v1
 * sample_id: codenet_2b44792414996113_variant_a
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
int count_stride_limited_sums(const int *values, int length, int choose, int target, int stride, int min_keep)
{
    if (values == 0 || length <= 0 || choose < 0 || target < 0 || stride <= 0) {
        return 0;
    }
    if (choose == 0) {
        return target == 0 ? 1 : 0;
    }

    int usable = (length + stride - 1) / stride;
    if (choose > usable) {
        return 0;
    }

    long long width_ll = (long long)target + 1LL;
    long long cells_ll = (long long)(choose + 1) * width_ll;
    if (width_ll <= 0 || cells_ll <= 0 || cells_ll > 2000000LL) {
        return 0;
    }

    int width = (int)width_ll;
    int cells = (int)cells_ll;
    int dp[cells];

    for (int i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int idx = 0; idx < length; idx += stride) {
        int v = values[idx];
        if (v < min_keep || v > target) {
            continue;
        }

        for (int picked = choose; picked >= 1; --picked) {
            int *curr = dp + picked * width;
            int *prev = dp + (picked - 1) * width;

            for (int s = target; s >= v; --s) {
                int ways = prev[s - v];
                if (ways != 0) {
                    curr[s] += ways;
                }
            }
        }
    }

    return dp[choose * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_limited_sums(const int *values, int length, int choose, int target, int stride, int min_keep)
{
    if (values == 0 || length <= 0 || choose < 0 || target < 0 || stride <= 0) {
        return 0;
    }
    if (choose == 0) {
        return target == 0 ? 1 : 0;
    }

    int usable = (length + stride - 1) / stride;
    if (choose > usable) {
        return 0;
    }

    long long width_ll = (long long)target + 1LL;
    long long cells_ll = (long long)(choose + 1) * width_ll;
    if (width_ll <= 0 || cells_ll <= 0 || cells_ll > 2000000LL) {
        return 0;
    }

    int width = (int)width_ll;
    int cells = (int)cells_ll;
    int dp[cells];

    for (int i = 0; i < cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, vz, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int idx = 0; idx < length; idx += stride) {
        int v = values[idx];
        if (v < min_keep || v > target) {
            continue;
        }

        for (int picked = choose; picked >= 1; --picked) {
            int *curr = dp + picked * width;
            int *prev = dp + (picked - 1) * width;

            for (int s = v; s <= target; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(target - s + 1));
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + (s - v), vl);
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + s, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                __riscv_vse32_v_i32m1(curr + s, vsum, vl);
                s += (int)vl;
            }
        }
    }

    return dp[choose * width + target];
}
