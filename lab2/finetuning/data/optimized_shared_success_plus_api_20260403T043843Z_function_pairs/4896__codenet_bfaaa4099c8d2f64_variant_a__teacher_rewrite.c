/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4896
 * Dataset record id: teacher::codenet_bfaaa4099c8d2f64_variant_a::grounded_direct_v1
 * sample_id: codenet_bfaaa4099c8d2f64_variant_a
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
long long count_strided_combinations_sum(const int *arr, int n, int step, int pick, int target) {
    if (arr == 0 || n <= 0 || pick < 0 || target < 0) return 0;
    if (step <= 0) step = 1;
    if (pick == 0) return target == 0 ? 1 : 0;
    if (pick > 32 || target > 4096) return 0;

    long long dp[(32 + 1) * (4096 + 1)];
    for (int i = 0; i < (32 + 1) * (4096 + 1); ++i) dp[i] = 0;

    const int width = 4096 + 1;
    dp[0] = 1;

    for (int idx = 0; idx < n; idx += step) {
        int v = *(arr + idx);
        if (v < 0 || v > target) continue;

        for (int used = pick; used >= 1; --used) {
            int cur = used * width;
            int prev = (used - 1) * width;
            for (int s = target; s >= v; --s) {
                dp[cur + s] += dp[prev + (s - v)];
            }
        }
    }

    return dp[pick * width + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long count_strided_combinations_sum(const int *arr, int n, int step, int pick, int target)
{
    if (arr == 0 || n <= 0 || pick < 0 || target < 0) return 0;
    if (step <= 0) step = 1;
    if (pick == 0) return target == 0 ? 1 : 0;
    if (pick > 32 || target > 4096) return 0;

    long long dp[(32 + 1) * (4096 + 1)];
    for (int i = 0; i < (32 + 1) * (4096 + 1); ++i) dp[i] = 0;

    const int width = 4096 + 1;
    dp[0] = 1;

    for (int idx = 0; idx < n; idx += step) {
        int v = arr[idx];
        if (v < 0 || v > target) continue;

        for (int used = pick; used >= 1; --used) {
            int cur = used * width;
            int prev = (used - 1) * width;
            int64_t *cur_row = (int64_t *)&dp[cur];
            const int64_t *prev_row = (const int64_t *)&dp[prev];

            int s = v;
            while (s <= target) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(target - s + 1));
                int64_t *dst_ptr = cur_row + s;
                const int64_t *src_ptr = prev_row + (s - v);

                vint64m1_t vdst = __riscv_vle64_v_i64m1(dst_ptr, vl);
                vint64m1_t vsrc = __riscv_vle64_v_i64m1(src_ptr, vl);
                vint64m1_t vsum = __riscv_vadd_vv_i64m1(vdst, vsrc, vl);
                __riscv_vse64_v_i64m1(dst_ptr, vsum, vl);

                s += (int)vl;
            }
        }
    }

    return dp[pick * width + target];
}
