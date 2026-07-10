/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7250
 * Dataset record id: teacher::codenet_290b0112ba665721_simple_seed::grounded_direct_v1
 * sample_id: codenet_290b0112ba665721_simple_seed
 * split: test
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
int simple_seed_retry(const int *V, int N, int n, int *dp) {
    int ans = 1;
    int width = n + 1;
    dp[n] = 0;
    for (int i = 0; i < N && V[i] >= 0 && V[i] <= n; ++i) {
        dp[V[i]] = 1;
    }
    for (int i = 1; i < 6; ++i) {
        dp[i * width + n] = dp[(i - 1) * width + n];
    }
    ans = dp[5 * width + n] ? 0 : 1;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_retry(const int *V, int N, int n, int *dp)
{
    int ans = 1;
    int width = n + 1;
    dp[n] = 0;

    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vv = __riscv_vle32_v_i32m1((const int32_t *)(V + i), vl);

        vbool32_t neg = __riscv_vmslt_vx_i32m1_b32(vv, 0, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vv, n, vl);
        vbool32_t fail = __riscv_vmor_mm_b32(neg, gt, vl);

        long first_fail = __riscv_vfirst_m_b32(fail, vl);
        if (first_fail < 0) {
            vuint32m1_t off = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vv), 2, vl);
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vsoxei32_v_i32m1((int32_t *)dp, off, ones, vl);
            i += (int)vl;
        } else {
            size_t good = (size_t)first_fail;
            if (good) {
                vuint32m1_t off = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vv), 2, good);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, good);
                __riscv_vsoxei32_v_i32m1((int32_t *)dp, off, ones, good);
                i += (int)good;
            }
            break;
        }
    }

    for (int j = 1; j < 6; ++j) {
        dp[j * width + n] = dp[(j - 1) * width + n];
    }
    ans = dp[5 * width + n] ? 0 : 1;
    return ans;
}
