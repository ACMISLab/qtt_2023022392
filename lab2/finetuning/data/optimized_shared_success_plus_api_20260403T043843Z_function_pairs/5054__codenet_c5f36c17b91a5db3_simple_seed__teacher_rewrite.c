/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5054
 * Dataset record id: teacher::codenet_c5f36c17b91a5db3_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5f36c17b91a5db3_simple_seed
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
int solve(int n, int *memo) {
    int s_min = n + 1;
    for (int i = 1; i <= n; ++i) {
        int t = i * (i + 1) * (i + 2) / 6;
        int valid = (t <= n);
        int s = valid ? memo[n - t] : 0;
        int better = valid && (s > 0) && (s < s_min);
        s_min = better ? s : s_min;
    }
    memo[n] = (s_min <= n) ? (s_min + 1) : 0;
    return memo[n];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(int n, int *memo)
{
    const int invalid = n + 1;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(invalid, vlmax);

    for (int i = 1; i <= n;) {
        int t0 = i * (i + 1) * (i + 2) / 6;
        if (t0 > n) break;

        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i + 1));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vi =
            __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl));

        vint32m1_t vprod = __riscv_vmul_vv_i32m1(vi, __riscv_vadd_vx_i32m1(vi, 1, vl), vl);
        vprod = __riscv_vmul_vv_i32m1(vprod, __riscv_vadd_vx_i32m1(vi, 2, vl), vl);
        vint32m1_t vt = __riscv_vdiv_vx_i32m1(vprod, 6, vl);

        vbool32_t m_valid = __riscv_vmsle_vx_i32m1_b32(vt, n, vl);
        vint32m1_t vidx = __riscv_vrsub_vx_i32m1(vt, n, vl);
        vuint32m1_t voff = __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), 2, vl);

        vint32m1_t vs = __riscv_vloxei32_v_i32m1_m(m_valid, memo, voff, vl);
        vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vs, 0, vl);
        vbool32_t m_keep = __riscv_vmand_mm_b32(m_valid, m_pos, vl);
        vint32m1_t vcand = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(invalid, vl), vs, m_keep, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vcand, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, __riscv_vmv_v_x_i32m1(invalid, vlmax), vlmax);
    int s_min = __riscv_vmv_x_s_i32m1_i32(vred);

    memo[n] = (s_min <= n) ? (s_min + 1) : 0;
    return memo[n];
}
