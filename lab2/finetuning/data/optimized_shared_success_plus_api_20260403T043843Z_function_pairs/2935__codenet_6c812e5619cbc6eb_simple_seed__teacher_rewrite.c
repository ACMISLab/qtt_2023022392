/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2935
 * Dataset record id: teacher::codenet_6c812e5619cbc6eb_simple_seed::grounded_direct_v1
 * sample_id: codenet_6c812e5619cbc6eb_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void bellman_ford_simple(int n, int m, int s, const int es[][3], int *ds)
{
    const int INF = 2147483647;
    for (int i = 0; i < n; ++i) {
        ds[i] = INF;
    }
    ds[s] = 0;
    while (1) {
        int update = 0;
        for (int i = 0; i < m; ++i) {
            int u = es[i][0];
            int v = es[i][1];
            int w = es[i][2];
            if (ds[u] != INF && ds[v] > ds[u] + w) {
                ds[v] = ds[u] + w;
                update = 1;
            }
        }
        if (!update) {
            break;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bellman_ford_simple(int n, int m, int s, const int es[][3], int *ds)
{
    const int32_t INF = 2147483647;

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vint32m1_t vinf = __riscv_vmv_v_x_i32m1((int32_t)INF, vl);
            __riscv_vse32_v_i32m1((int32_t *)(ds + i), vinf, vl);
            i += (int)vl;
        }
    }

    if ((unsigned)s < (unsigned)n) {
        ds[s] = 0;
    }

    while (1) {
        int update = 0;

        int i = 0;
        while (i < m) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
            vint32m1x3_t seg = __riscv_vlseg3e32_v_i32m1x3((const int32_t *)&es[i][0], vl);
            vint32m1_t vu = seg.__val[0];
            vint32m1_t vv = seg.__val[1];
            vint32m1_t vw = seg.__val[2];

            vuint32m1_t idx_u = __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vu), (uint32_t)sizeof(int32_t), vl);
            vuint32m1_t idx_v = __riscv_vmul_vx_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(vv), (uint32_t)sizeof(int32_t), vl);

            vint32m1_t vdu = __riscv_vluxei32_v_i32m1((const int32_t *)ds, idx_u, vl);
            vint32m1_t vdv = __riscv_vluxei32_v_i32m1((const int32_t *)ds, idx_v, vl);
            vint32m1_t vcand = __riscv_vadd_vv_i32m1(vdu, vw, vl);

            vbool32_t m_ok = __riscv_vmsne_vx_i32m1_b32(vdu, INF, vl);
            vbool32_t m_lt = __riscv_vmsgt_vv_i32m1_b32(vdv, vcand, vl);
            vbool32_t m_upd = __riscv_vmand_mm_b32(m_ok, m_lt, vl);

            if (__riscv_vcpop_m_b32(m_upd, vl) != 0) {
                update = 1;
            }

            __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)ds, idx_v, vcand, vl);

            i += (int)vl;
        }

        if (!update) {
            break;
        }
    }
}
