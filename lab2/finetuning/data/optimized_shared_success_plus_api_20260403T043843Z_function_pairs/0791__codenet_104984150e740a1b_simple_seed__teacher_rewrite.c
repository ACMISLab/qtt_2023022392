/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0791
 * Dataset record id: teacher::codenet_104984150e740a1b_simple_seed::grounded_direct_v1
 * sample_id: codenet_104984150e740a1b_simple_seed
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
int solve(int n, const int *p, int *memo) {
    if (memo[n] >= 0) return memo[n];
    int ans = 1000000000;
    for (int i = 180; i > 0; --i) {
        int step = p[i];
        int prev = (n >= step) ? memo[n - step] : -1;
        int cand = (prev >= 0) ? (prev + 1) : ans;
        ans = (cand < ans) ? cand : ans;
    }
    memo[n] = ans;
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, const int *p, int *memo)
{
    int cached = memo[n];
    if (cached >= 0) return cached;

    const int inf = 1000000000;
    size_t vlmax = __riscv_vsetvl_e32m1(180);

    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(inf, vlmax);

    for (int i = 180; i > 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)i);
        int base = i - (int)vl + 1;

        vint32m1_t vstep = __riscv_vle32_v_i32m1((const int32_t *)(p + base), vl);
        vbool32_t mstep = __riscv_vmsle_vx_i32m1_b32(vstep, n, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);

        vint32m1_t vidx = __riscv_vsub_vv_i32m1(vn, vstep, vl);
        vidx = __riscv_vmerge_vvm_i32m1(vzero, vidx, mstep, vl);

        vuint32m1_t uidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vuint32m1_t voff = __riscv_vmul_vx_u32m1(uidx, (unsigned)4, vl);

        vint32m1_t vprev = __riscv_vluxei32_v_i32m1((const int32_t *)memo, voff, vl);
        vprev = __riscv_vmerge_vvm_i32m1(vneg1, vprev, mstep, vl);

        vbool32_t mprev = __riscv_vmsge_vx_i32m1_b32(vprev, 0, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vprev, 1, vl);
        vcand = __riscv_vmerge_vvm_i32m1(vinf, vcand, mprev, vl);

        vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vl);
        i = base - 1;
    }

    vlmax = __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(inf, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    int ans = __riscv_vmv_x_s_i32m1_i32(vred);

    memo[n] = ans;
    return ans;
}
