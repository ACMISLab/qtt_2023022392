/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7094
 * Dataset record id: teacher::codenet_cbc527d719cacb2d_variant_a::grounded_direct_v1
 * sample_id: codenet_cbc527d719cacb2d_variant_a
 * split: val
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
int count_subset_sum_strided(const int *num, int n, int start, int step, int k, int target) {
    if (num == 0 || n <= 0 || step <= 0 || k < 0 || target < 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        return (k == 0 && target == 0) ? 1 : 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;
    int dp[cells];

    for (int i = 0; i < cells; ++i) {
        dp[i] = 0;
    }
    dp[0] = 1;

    for (int i = start; i < n; i += step) {
        int v = num[i];
        if (v < 0 || v > target) {
            continue;
        }

        for (int cnt = k; cnt >= 1; --cnt) {
            int *row = dp + cnt * width;
            int *prev = row - width;

            for (int t = target; t >= v; --t) {
                if (prev[t - v] != 0) {
                    row[t] += prev[t - v];
                }
            }
        }
    }

    return dp[k * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_subset_sum_strided(const int *num, int n, int start, int step, int k, int target)
{
    if (num == 0 || n <= 0 || step <= 0 || k < 0 || target < 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        return (k == 0 && target == 0) ? 1 : 0;
    }

    int width = target + 1;
    int cells = (k + 1) * width;
    int dp[cells];

    for (int i = 0; i < cells; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cells - i));
        vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dp + i, zeros, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int i = start; i < n; i += step) {
        const int v = num[i];
        if (v < 0 || v > target) {
            continue;
        }

        const int span = target - v + 1;
        for (int cnt = k; cnt >= 1; --cnt) {
            int *row = dp + cnt * width;
            int *prev = row - width;
            int *rowv = row + v;

            for (int base = 0; base < span; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - base));
                vint32m1_t vr = __riscv_vle32_v_i32m1(rowv + base, vl);
                vint32m1_t vp = __riscv_vle32_v_i32m1(prev + base, vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(vr, vp, vl);
                __riscv_vse32_v_i32m1(rowv + base, vs, vl);
                base += (int)vl;
            }
        }
    }

    return dp[k * width + target];
}
