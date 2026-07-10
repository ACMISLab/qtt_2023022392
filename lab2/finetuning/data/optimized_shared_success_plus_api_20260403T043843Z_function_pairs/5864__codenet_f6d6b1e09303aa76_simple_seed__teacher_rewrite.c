/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5864
 * Dataset record id: teacher::codenet_f6d6b1e09303aa76_simple_seed::grounded_direct_v1
 * sample_id: codenet_f6d6b1e09303aa76_simple_seed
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
int select_and_mark_min(int *dis, int *vis, int sum, int inf) {
    int u = -1;
    int minv = inf;
    for (int j = 0; j <= sum; ++j) {
        if (*(vis + j) == 0 && *(dis + j) < minv) {
            minv = *(dis + j);
            u = j;
        }
    }
    if (u >= 0) {
        vis[u] = 1;
    }
    return u;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_and_mark_min(int *dis, int *vis, int sum, int inf)
{
    if (sum < 0) {
        return -1;
    }

    const int32_t *dis32 = (const int32_t *)(const void *)dis;
    const int32_t *vis32 = (const int32_t *)(const void *)vis;

    const size_t n = (size_t)((unsigned int)sum + 1u);
    const size_t vl = __riscv_vsetvl_e32m1(n);

    const vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);

    vint32m1_t vmin = vinf;
    vuint32m1_t vidx_best = __riscv_vmv_v_x_u32m1(0u, vl);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    const size_t vec_end = n - (n % vl);
    for (size_t j = 0; j < vec_end; j += vl) {
        const vint32m1_t vdis = __riscv_vle32_v_i32m1(dis32 + j, vl);
        const vint32m1_t vvis = __riscv_vle32_v_i32m1(vis32 + j, vl);

        const vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        const vint32m1_t vdis_masked =
            __riscv_vmerge_vxm_i32m1(vdis, inf, m_unvis, vl);

        const vbool32_t m_better =
            __riscv_vmslt_vv_i32m1_b32(vdis_masked, vmin, vl);
        vmin = __riscv_vmerge_vvm_i32m1(vdis_masked, vmin, m_better, vl);

        const vuint32m1_t vidx_cur =
            __riscv_vadd_vx_u32m1(vid, (unsigned int)j, vl);
        vidx_best = __riscv_vmerge_vvm_u32m1(vidx_cur, vidx_best, m_better, vl);
    }

    const vint32m1_t vmin_red = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinf, vl);
    int minv = (int)__riscv_vmv_x_s_i32m1_i32(vmin_red);
    int u = -1;

    if (minv != inf) {
        const vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vmin, minv, vl);
        const vuint32m1_t vhuge = __riscv_vmv_v_x_u32m1(~0u, vl);
        const vuint32m1_t vidx_f =
            __riscv_vmerge_vxm_u32m1(vidx_best, ~0u, m_eq, vl);
        const vuint32m1_t vidx_red =
            __riscv_vredminu_vs_u32m1_u32m1(vidx_f, vhuge, vl);
        u = (int)__riscv_vmv_x_s_u32m1_u32(vidx_red);
    }

    for (size_t j = vec_end; j < n; ++j) {
        const int vis_j = vis[j];
        const int dis_j = dis[j];
        if (vis_j == 0 && dis_j < minv) {
            minv = dis_j;
            u = (int)j;
        }
    }

    if (u >= 0) {
        vis[u] = 1;
    }
    return u;
}
