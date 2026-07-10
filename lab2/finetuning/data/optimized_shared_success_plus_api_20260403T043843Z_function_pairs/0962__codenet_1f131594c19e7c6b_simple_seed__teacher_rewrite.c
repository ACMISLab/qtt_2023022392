/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0962
 * Dataset record id: teacher::codenet_1f131594c19e7c6b_simple_seed::grounded_direct_v1
 * sample_id: codenet_1f131594c19e7c6b_simple_seed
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
void relax_dp_step(const int *dp, int *dp_next, int n, int step)
{
    for (int i = 0; i + step < n; ++i) {
        int idx = i + step;
        int cand = dp[i] + 1;
        int cur = dp_next[idx];
        dp_next[idx] = cur > cand ? cand : cur;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_dp_step(const int *dp, int *dp_next, int n, int step)
{
    if (step < 0) {
        for (int i = 0; i + step < n; ++i) {
            int idx = i + step;
            int cand = dp[i] + 1;
            int cur = dp_next[idx];
            dp_next[idx] = cur > cand ? cand : cur;
        }
        return;
    }

    if (step >= n) {
        return;
    }

    int count = n - step;
    const int32_t *src = (const int32_t *)dp;
    int32_t *dst = (int32_t *)dp_next + step;

    if (dp_next == (int *)dp && step == 1) {
        for (int i = 0; i + step < n; ++i) {
            int idx = i + step;
            int cand = dp[i] + 1;
            int cur = dp_next[idx];
            dp_next[idx] = cur > cand ? cand : cur;
        }
        return;
    }

    int limit_vl = (dp_next == (int *)dp && step > 1) ? step : 0;

    for (int i = 0; i < count; ) {
        size_t avl = (size_t)(count - i);
        if (limit_vl > 0 && avl > (size_t)limit_vl) {
            avl = (size_t)limit_vl;
        }

        size_t vl = __riscv_vsetvl_e32m1(avl);

        vint32m1_t vdp = __riscv_vle32_v_i32m1(src + i, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdp, 1, vl);
        vint32m1_t vcur = __riscv_vle32_v_i32m1(dst + i, vl);
        vint32m1_t vout = __riscv_vmin_vv_i32m1(vcur, vcand, vl);
        __riscv_vse32_v_i32m1(dst + i, vout, vl);

        i += (int)vl;
    }
}
