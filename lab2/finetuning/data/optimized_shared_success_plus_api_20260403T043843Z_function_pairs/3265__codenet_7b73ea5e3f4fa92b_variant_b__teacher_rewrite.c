/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3265
 * Dataset record id: teacher::codenet_7b73ea5e3f4fa92b_variant_b::grounded_direct_v1
 * sample_id: codenet_7b73ea5e3f4fa92b_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compute_capped_prefix_paths(int rows, int cols, const int limits[rows][cols], int dp[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int c = 0; c < cols; ++c) {
        dp[0][c] = 1;
    }

    for (int r = 1; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int m = limits[r][c];
            if (m < 0) {
                m = 0;
            }
            if (m > c) {
                m = c;
            }

            int res = 0;
            for (int i = 0; i <= m; ++i) {
                res += dp[r - 1][c - i];
            }
            dp[r][c] = res;
        }
    }

    int total = 0;
    for (int c = 0; c < cols; ++c) {
        total += dp[rows - 1][c];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_capped_prefix_paths(int rows, int cols, const int limits[rows][cols], int dp[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int c0 = 0;
    while (c0 < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c0));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)&dp[0][c0], ones, vl);
        c0 += (int)vl;
    }

    int prefix[cols];

    for (int r = 1; r < rows; ++r) {
        prefix[0] = dp[r - 1][0];
        for (int c = 1; c < cols; ++c) {
            prefix[c] = prefix[c - 1] + dp[r - 1][c];
        }

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vint32m1_t vlim = __riscv_vle32_v_i32m1((const int32_t *)&limits[r][c], vl);
            vint32m1_t vm = __riscv_vmax_vx_i32m1(vlim, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vc_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);
            vint32m1_t vc = __riscv_vreinterpret_v_u32m1_i32m1(vc_u);
            vm = __riscv_vmin_vv_i32m1(vm, vc, vl);

            vint32m1_t vlow = __riscv_vsub_vv_i32m1(vc, vm, vl);
            vint32m1_t vidx = __riscv_vsub_vx_i32m1(vlow, 1, vl);
            vidx = __riscv_vmax_vx_i32m1(vidx, 0, vl);

            vuint32m1_t voff =
                __riscv_vsll_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vidx), 2, vl);
            vint32m1_t vpref_low =
                __riscv_vluxei32_v_i32m1((const int32_t *)prefix, voff, vl);
            vint32m1_t vpref_c = __riscv_vle32_v_i32m1((const int32_t *)(prefix + c), vl);

            vbool32_t mlow_gt0 = __riscv_vmsne_vx_i32m1_b32(vlow, 0, vl);
            vint32m1_t vres = __riscv_vsub_vv_i32m1_m(mlow_gt0, vpref_c, vpref_low, vl);
            __riscv_vse32_v_i32m1((int32_t *)&dp[r][c], vres, vl);

            c += (int)vl;
        }
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vlmax);

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)&dp[rows - 1][c], vl);
        vsum = __riscv_vadd_vv_i32m1_tu(vsum, vsum, v, vl);
        c += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
