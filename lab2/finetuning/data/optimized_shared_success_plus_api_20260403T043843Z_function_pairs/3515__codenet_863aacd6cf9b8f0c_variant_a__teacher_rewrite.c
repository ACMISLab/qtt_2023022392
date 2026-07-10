/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3515
 * Dataset record id: teacher::codenet_863aacd6cf9b8f0c_variant_a::grounded_direct_v1
 * sample_id: codenet_863aacd6cf9b8f0c_variant_a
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
int count_strided_pick_sum(const int *arr, int n, int start, int d, int target, int stride) {
    if (arr == 0 || n <= 0 || d < 0 || target < 0 || stride <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= n) return (d == 0 && target == 0) ? 1 : 0;

    int cols = target + 1;
    int dp[(d + 1) * (target + 1)];
    for (int i = 0; i < (d + 1) * cols; ++i) dp[i] = 0;
    dp[0] = 1;

    for (int idx = start; idx < n; idx += stride) {
        int v = arr[idx];
        if (v < 0 || v > target) continue;
        for (int used = d; used >= 1; --used) {
            int *cur = dp + used * cols;
            int *prev = dp + (used - 1) * cols;
            for (int s = target; s >= v; --s) {
                cur[s] += prev[s - v];
            }
        }
    }

    int result = 0;
    int *last = dp + d * cols;
    for (int s = 0; s <= target; ++s) {
        if (s == target) result += last[s];
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_pick_sum(const int *arr, int n, int start, int d, int target, int stride)
{
    if (arr == 0 || n <= 0 || d < 0 || target < 0 || stride <= 0) return 0;
    if (start < 0) start = 0;
    if (start >= n) return (d == 0 && target == 0) ? 1 : 0;

    int cols = target + 1;
    int total = (d + 1) * cols;
    int dp[total];
    int i = 0;
    int32_t *dp32 = (int32_t *)dp;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(dp32 + i, vzero, vl);
        i += (int)vl;
    }
    dp[0] = 1;

    for (int idx = start; idx < n; idx += stride) {
        int v = arr[idx];
        if (v < 0 || v > target) continue;
        for (int used = d; used >= 1; --used) {
            int *cur = dp + used * cols;
            int *prev = dp + (used - 1) * cols;
            int s_hi = target;
            while (s_hi >= v) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(s_hi - v + 1));
                int s_lo = s_hi - (int)vl + 1;
                vint32m8_t vcur = __riscv_vle32_v_i32m8(cur + s_lo, vl);
                vint32m8_t vprev = __riscv_vle32_v_i32m8(prev + (s_lo - v), vl);
                vint32m8_t vsum = __riscv_vadd_vv_i32m8(vcur, vprev, vl);
                __riscv_vse32_v_i32m8(cur + s_lo, vsum, vl);
                s_hi = s_lo - 1;
            }
        }
    }
    return dp[d * cols + target];
}
