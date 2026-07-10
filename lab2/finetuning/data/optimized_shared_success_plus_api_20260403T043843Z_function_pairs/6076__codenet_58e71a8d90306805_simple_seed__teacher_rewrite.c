/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6076
 * Dataset record id: teacher::codenet_58e71a8d90306805_simple_seed::whitelist_strict_v1
 * sample_id: codenet_58e71a8d90306805_simple_seed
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
int rec(int x, const int *n4, int s4, int *dp) {
    int ans = x + 1;
    for (int i = 0; i < s4; ++i) {
        int v = n4[i];
        int cand = (v <= x) ? (x - v + 1) : (x + 1);
        dp[i] = cand;
        ans = cand < ans ? cand : ans;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rec(int x, const int *n4, int s4, int *dp)
{
    int ans = x + 1;
    if (s4 <= 0) return ans;

    const int32_t *in = (const int32_t *)n4;
    int32_t *out = (int32_t *)dp;
    int32_t xp1 = (int32_t)(x + 1);

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)s4);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(xp1, vlmax);

    for (int i = 0; i < s4; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(s4 - i));
        const vint32m1_t vv = __riscv_vle32_v_i32m1(in + i, vl);
        const vint32m1_t vsub = __riscv_vrsub_vx_i32m1(vv, xp1, vl);
        const vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vv, (int32_t)x, vl);
        const vint32m1_t vxp1 = __riscv_vmv_v_x_i32m1(xp1, vl);
        const vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(vsub, vxp1, m_gt, vl);
        __riscv_vse32_v_i32m1(out + i, vcand, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);
        i += (int)vl;
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1(xp1, vlmax);
    const vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit, vlmax);
    __riscv_vse32_v_i32m1(&ans, vred, 1);

    return ans;
}
