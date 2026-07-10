/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0823
 * Dataset record id: teacher::codenet_12aa74f312381c2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_12aa74f312381c2a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int dp_case0_min_cube(int a, int ret, const int *restrict dp_b1, int *restrict memo_b0) {
    for (int i = 0; (long long)i * i * i <= a; ++i) {
        int idx = a - (int)((long long)i * i * i);
        int candidate = dp_b1[idx] + i;
        ret = candidate < ret ? candidate : ret;
    }
    memo_b0[a] = ret;
    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int dp_case0_min_cube(int a, int ret, const int *restrict dp_b1, int *restrict memo_b0)
{
    int i_max = 0;
    while ((long long)(i_max + 1) * (long long)(i_max + 1) * (long long)(i_max + 1) <= (long long)a) {
        ++i_max;
    }

    const int n = i_max + 1;
    const int32_t *restrict dp32 = (const int32_t *)dp_b1;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vbest = __riscv_vmv_v_x_i32m1(ret, vlmax);
    vint32m1_t va = __riscv_vmv_v_x_i32m1(a, vlmax);

    int base = 0;
    for (; base + (int)vlmax <= n; base += (int)vlmax) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t vi_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)base, vlmax);
        vint32m1_t vi = __riscv_vreinterpret_v_u32m1_i32m1(vi_u);

        vint32m1_t vsq = __riscv_vmul_vv_i32m1(vi, vi, vlmax);
        vint32m1_t vcube = __riscv_vmul_vv_i32m1(vsq, vi, vlmax);
        vint32m1_t vidx = __riscv_vsub_vv_i32m1(va, vcube, vlmax);

        vuint32m1_t vidx_u = __riscv_vreinterpret_v_i32m1_u32m1(vidx);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(vidx_u, 2, vlmax);
        vint32m1_t vdp = __riscv_vluxei32_v_i32m1(dp32, voff, vlmax);
        vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdp, vi, vlmax);
        vbest = __riscv_vmin_vv_i32m1(vbest, vcand, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(ret, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vbest, vinit, vlmax);
    int32_t best = 0;
    __riscv_vse32_v_i32m1(&best, vred, 1);
    ret = (int)best;

    for (int i = base; i < n; ++i) {
        int idx = a - (int)((long long)i * (long long)i * (long long)i);
        int candidate = dp_b1[idx] + i;
        ret = candidate < ret ? candidate : ret;
    }

    memo_b0[a] = ret;
    return ret;
}
