/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0731
 * Dataset record id: teacher::codenet_0cae1186fbd1fa5f_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cae1186fbd1fa5f_simple_seed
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
int SP(int s, int m, const int *edges, int *d){
    const int INF = 1000000000;
    int pass = 0;
    d[s] = 0;
    while (pass < m) {
        int i = 0;
        int update = 0;
        while (i < m) {
            int u = edges[i * 3];
            int v = edges[i * 3 + 1];
            int w = edges[i * 3 + 2];
            if (d[u] != INF) {
                int nd = d[u] + w;
                if (d[v] > nd) {
                    d[v] = nd;
                    update = 1;
                }
            }
            i++;
        }
        if (!update) {
            break;
        }
        pass++;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int SP(int s, int m, const int *edges, int *d)
{
    const int INF = 1000000000;
    int pass = 0;
    d[s] = 0;

    while (pass < m) {
        int i = 0;
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vbool32_t update_mask = __riscv_vmsne_vv_i32m1_b32(vzero, vzero, vlmax);

        const ptrdiff_t stride = (ptrdiff_t)(3 * sizeof(int32_t));
        const int32_t *edges32 = (const int32_t *)(const void *)edges;
        int32_t *d32 = (int32_t *)(void *)d;

        while (i < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            const int32_t *base = edges32 + (size_t)i * 3u;

            vuint32m1_t vu = __riscv_vlse32_v_u32m1((const uint32_t *)(const void *)(base + 0), stride, vl);
            vuint32m1_t vv = __riscv_vlse32_v_u32m1((const uint32_t *)(const void *)(base + 1), stride, vl);
            vint32m1_t vw = __riscv_vlse32_v_i32m1(base + 2, stride, vl);

            vuint32m1_t idx_u = __riscv_vmul_vx_u32m1(vu, (uint32_t)sizeof(int32_t), vl);
            vuint32m1_t idx_v = __riscv_vmul_vx_u32m1(vv, (uint32_t)sizeof(int32_t), vl);

            vint32m1_t du = __riscv_vluxei32_v_i32m1(d32, idx_u, vl);
            vint32m1_t dv = __riscv_vluxei32_v_i32m1(d32, idx_v, vl);

            vbool32_t m_du = __riscv_vmsne_vx_i32m1_b32(du, INF, vl);
            vint32m1_t nd = __riscv_vadd_vv_i32m1(du, vw, vl);
            vbool32_t m_relax = __riscv_vmsgt_vv_i32m1_b32(dv, nd, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_du, m_relax, vl);

            __riscv_vsuxei32_v_i32m1_m(m_upd, d32, idx_v, nd, vl);
            update_mask = __riscv_vmor_mm_b32(update_mask, m_upd, vl);

            i += (int)vl;
        }

        int update = (__riscv_vcpop_m_b32(update_mask, vlmax) != 0);
        if (!update) {
            break;
        }
        pass++;
    }

    return 0;
}
