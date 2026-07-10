/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3560
 * Dataset record id: teacher::codenet_88812366ef159bbc_simple_seed::grounded_direct_v1
 * sample_id: codenet_88812366ef159bbc_simple_seed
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
void relax_spfa_step(int maxn, int src, int u, const int *G, int *d, int *inq)
{
    int g_row = u * maxn;
    int d_row = src * maxn;
    int du = d[d_row + u];
    for (int i = 0; i < maxn; ++i)
    {
        int w = G[g_row + i];
        if (w != -1 && du + w < d[d_row + i])
        {
            d[d_row + i] = du + w;
            if (!inq[i])
            {
                inq[i] = 1;
            }
        }
    }
    inq[u] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void relax_spfa_step(int maxn, int src, int u, const int *G, int *d, int *inq)
{
    int g_row = u * maxn;
    int d_row = src * maxn;
    int du = d[d_row + u];

    for (int i = 0; i < maxn; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(maxn - i));

        const int32_t *g_ptr = (const int32_t *)(G + g_row + i);
        int32_t *d_ptr = (int32_t *)(d + d_row + i);
        int32_t *inq_ptr = (int32_t *)(inq + i);

        vint32m1_t vw = __riscv_vle32_v_i32m1(g_ptr, vl);
        vint32m1_t vd = __riscv_vle32_v_i32m1(d_ptr, vl);

        vbool32_t m_edge = __riscv_vmsne_vx_i32m1_b32(vw, -1, vl);
        vint32m1_t vnew = __riscv_vadd_vx_i32m1(vw, (int32_t)du, vl);
        vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(vnew, vd, vl);
        vbool32_t m_upd = __riscv_vmand_mm_b32(m_edge, m_lt, vl);

        __riscv_vse32_v_i32m1_m(m_upd, d_ptr, vnew, vl);

        vint32m1_t vinq = __riscv_vle32_v_i32m1(inq_ptr, vl);
        vbool32_t m_inq0 = __riscv_vmseq_vx_i32m1_b32(vinq, 0, vl);
        vbool32_t m_set = __riscv_vmand_mm_b32(m_upd, m_inq0, vl);
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1_m(m_set, inq_ptr, vones, vl);

        i += (int)vl;
    }

    inq[u] = 0;
}
