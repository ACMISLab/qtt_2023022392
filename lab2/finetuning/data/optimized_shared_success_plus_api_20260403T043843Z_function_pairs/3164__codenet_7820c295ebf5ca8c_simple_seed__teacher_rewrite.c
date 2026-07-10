/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3164
 * Dataset record id: teacher::codenet_7820c295ebf5ca8c_simple_seed::grounded_direct_v1
 * sample_id: codenet_7820c295ebf5ca8c_simple_seed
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
int select_min_unvisited_node(const int *dist, int *vis, int m)
{
    int idx = -1;
    int min_val = 0;
    for (int j = 0; j <= m; ++j) {
        if (!vis[j] && (idx < 0 || dist[j] < min_val)) {
            idx = j;
            min_val = dist[j];
        }
    }
    if (idx >= 0) {
        vis[idx] = 1;
    }
    return idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_min_unvisited_node(const int *dist, int *vis, int m)
{
    if (m < 0) {
        return -1;
    }

    const int n = m + 1;
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const int32_t vmax = (int32_t)INT32_MAX;

    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(vmax, vlmax);

    size_t j = 0;
    for (; j + vlmax <= (size_t)n; j += vlmax) {
        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vlmax);
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vlmax);

        vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vlmax);
        vbool32_t m_vis = __riscv_vmnot_m_b32(m_unvis, vlmax);

        vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vdist, vmax, m_vis, vlmax);
        vmin = __riscv_vmin_vv_i32m1(vmin, vmasked, vlmax);
    }
    if (j < (size_t)n) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - j);
        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vl);
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);

        vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        vbool32_t m_vis = __riscv_vmnot_m_b32(m_unvis, vl);

        vint32m1_t vmasked = __riscv_vmerge_vxm_i32m1(vdist, vmax, m_vis, vl);
        vmin = __riscv_vmin_vv_i32m1_tu(vmin, vmin, vmasked, vl);
    }

    vint32m1_t vmin_init = __riscv_vmv_v_x_i32m1(vmax, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin_init, vlmax);
    const int min_val = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    int idx = -1;
    for (j = 0; j < (size_t)n; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)n - j);
        vint32m1_t vdist = __riscv_vle32_v_i32m1((const int32_t *)(dist + j), vl);
        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + j), vl);

        vbool32_t m_unvis = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vdist, min_val, vl);
        vbool32_t m = __riscv_vmand_mm_b32(m_unvis, m_eq, vl);

        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) {
            idx = (int)j + (int)first;
            break;
        }
        j += vl;
    }

    if (idx >= 0) {
        vis[idx] = 1;
    }
    return idx;
}
