/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4574
 * Dataset record id: teacher::codenet_b0a2ca0a7fcccf79_simple_seed::grounded_direct_v1
 * sample_id: codenet_b0a2ca0a7fcccf79_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void solve(int *dp, int *adp, int n, int inf) {
    for (int i = 0; i < n; ++i) {
        dp[i] = inf;
        dp[n + i] = inf;
        adp[i] = inf;
        adp[n + i] = inf;
    }
    dp[0] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void solve(int *dp, int *adp, int n, int inf)
{
    int32_t *dp0 = (int32_t *)dp;
    int32_t *dp1 = (int32_t *)(dp + n);
    int32_t *adp0 = (int32_t *)adp;
    int32_t *adp1 = (int32_t *)(adp + n);

    size_t vl = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)inf, vl);

    int i = 0;
    for (; i + (int)vl <= n; i += (int)vl) {
        __riscv_vse32_v_i32m1(dp0 + i, vinf, vl);
        __riscv_vse32_v_i32m1(dp1 + i, vinf, vl);
        __riscv_vse32_v_i32m1(adp0 + i, vinf, vl);
        __riscv_vse32_v_i32m1(adp1 + i, vinf, vl);
    }
    for (; i < n; ++i) {
        dp0[i] = inf;
        dp1[i] = inf;
        adp0[i] = inf;
        adp1[i] = inf;
    }
    dp[0] = 0;
}
