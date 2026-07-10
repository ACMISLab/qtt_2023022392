/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5801
 * Dataset record id: teacher::codenet_f1db2d632763abbb_simple_seed::grounded_direct_v1
 * sample_id: codenet_f1db2d632763abbb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed_dp(const int *v, int n, int dp[][21]) {
    if (n < 2) return 0;
    dp[1][v[0]] = 1;
    for (int i = 1; i < n - 1; ++i) {
        for (int j = 0; j <= 20; ++j) {
            int cur = dp[i][j];
            int add = j + v[i];
            int sub = j - v[i];
            if ((unsigned)add <= 20u) dp[i + 1][add] += cur;
            if ((unsigned)sub <= 20u) dp[i + 1][sub] += cur;
        }
    }
    return ((unsigned)v[n - 1] <= 20u) ? dp[n - 1][v[n - 1]] : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_dp(const int *v, int n, int dp[][21])
{
    if (n < 2) return 0;

    dp[1][v[0]] = 1;

    for (int i = 1; i < n - 1; ++i) {
        const int32_t *src_row = (const int32_t *)&dp[i][0];
        int32_t *dst_row = (int32_t *)&dp[i + 1][0];
        const int vi = v[i];

        for (int pass = 0; pass < 2; ++pass) {
            const int delta = (pass == 0) ? vi : -vi;

            int start = (delta > 0) ? delta : 0;
            int end = (20 + delta < 20) ? (20 + delta) : 20;
            if (end < 0 || start > 20 || start > end) {
                continue;
            }

            const int len = end - start + 1;
            const int32_t *srcp = src_row + (start - delta);
            int32_t *dstp = dst_row + start;

            for (int idx = 0; idx < len; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - idx));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(srcp + idx, vl);
                vint32m1_t vdst = __riscv_vle32_v_i32m1(dstp + idx, vl);
                __riscv_vse32_v_i32m1(dstp + idx, __riscv_vadd_vv_i32m1(vdst, vsrc, vl), vl);
                idx += (int)vl;
            }
        }
    }

    return ((unsigned)v[n - 1] <= 20u) ? dp[n - 1][v[n - 1]] : 0;
}
