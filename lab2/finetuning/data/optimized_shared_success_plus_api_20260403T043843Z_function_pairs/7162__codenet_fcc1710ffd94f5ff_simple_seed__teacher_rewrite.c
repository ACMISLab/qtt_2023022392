/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7162
 * Dataset record id: teacher::codenet_fcc1710ffd94f5ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_fcc1710ffd94f5ff_simple_seed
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
void relax_node(int index, int m, int *d, const int *dis, int *vis) {
    vis[index] = 0;
    for (int i = 0; i <= m; ++i) {
        int cand = d[index] + dis[index * (m + 1) + i];
        if (d[i] > cand) {
            d[i] = cand;
            if (!vis[i]) vis[i] = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_node(int index, int m, int *d, const int *dis, int *vis)
{
    vis[index] = 0;

    int n = m + 1;
    int32_t *d32 = (int32_t *)d;
    const int32_t *dis32 = (const int32_t *)dis;
    const int32_t *row = dis32 + (size_t)index * (size_t)n;

    const int32_t base0 = d32[index];

    for (int i = 0; i < index; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(index - i));

        const vint32m1_t vdis = __riscv_vle32_v_i32m1(row + i, vl);
        const vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdis, base0, vl);
        const vint32m1_t vd = __riscv_vle32_v_i32m1(d32 + i, vl);

        const vbool32_t m_upd = __riscv_vmsgt_vv_i32m1_b32(vd, vcand, vl);
        const vint32m1_t vd_new = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d32 + i, vd_new, vl);

        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + i), vl);
        const vbool32_t m_vis0 = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        const vbool32_t m_set = __riscv_vmand_mm_b32(m_upd, m_vis0, vl);
        vvis = __riscv_vmerge_vxm_i32m1(vvis, 1, m_set, vl);
        __riscv_vse32_v_i32m1((int32_t *)(vis + i), vvis, vl);

        i += (int)vl;
    }

    {
        int cand = (int)(d32[index] + row[index]);
        if (d32[index] > cand) {
            d32[index] = (int32_t)cand;
            if (!vis[index]) vis[index] = 1;
        }
    }

    const int32_t base1 = d32[index];

    for (int i = index + 1; i < n; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        const vint32m1_t vdis = __riscv_vle32_v_i32m1(row + i, vl);
        const vint32m1_t vcand = __riscv_vadd_vx_i32m1(vdis, base1, vl);
        const vint32m1_t vd = __riscv_vle32_v_i32m1(d32 + i, vl);

        const vbool32_t m_upd = __riscv_vmsgt_vv_i32m1_b32(vd, vcand, vl);
        const vint32m1_t vd_new = __riscv_vmin_vv_i32m1(vd, vcand, vl);
        __riscv_vse32_v_i32m1(d32 + i, vd_new, vl);

        vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(vis + i), vl);
        const vbool32_t m_vis0 = __riscv_vmseq_vx_i32m1_b32(vvis, 0, vl);
        const vbool32_t m_set = __riscv_vmand_mm_b32(m_upd, m_vis0, vl);
        vvis = __riscv_vmerge_vxm_i32m1(vvis, 1, m_set, vl);
        __riscv_vse32_v_i32m1((int32_t *)(vis + i), vvis, vl);

        i += (int)vl;
    }
}
