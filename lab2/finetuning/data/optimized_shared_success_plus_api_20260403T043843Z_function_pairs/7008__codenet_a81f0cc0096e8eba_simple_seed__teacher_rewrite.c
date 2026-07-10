/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7008
 * Dataset record id: teacher::codenet_a81f0cc0096e8eba_simple_seed::grounded_direct_v1
 * sample_id: codenet_a81f0cc0096e8eba_simple_seed
 * split: val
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
void relax_dp_step(int *dp, int n, int p) {
    for (int i = p; i < n; ++i) {
        int cand = dp[i - p] + 1;
        dp[i] = cand < dp[i] ? cand : dp[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_dp_step(int *dp, int n, int p)
{
    if (p <= 0) {
        for (int i = p; i < n; ++i) {
            int cand = dp[i - p] + 1;
            dp[i] = cand < dp[i] ? cand : dp[i];
        }
        return;
    }
    if (p >= n) return;

    int32_t *dp32 = (int32_t *)dp;

    for (int base_dst = p; base_dst < n; base_dst += p) {
        int len = n - base_dst;
        if (len > p) len = p;

        for (int j = 0; j < len;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - j));

            vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(dp32 + (base_dst - p) + j), vl);
            vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)(dp32 + base_dst + j), vl);
            vint32m1_t vcand = __riscv_vadd_vx_i32m1(vsrc, 1, vl);
            vint32m1_t vmin = __riscv_vmin_vv_i32m1(vdst, vcand, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dp32 + base_dst + j), vmin, vl);

            j += (int)vl;
        }
    }
}
