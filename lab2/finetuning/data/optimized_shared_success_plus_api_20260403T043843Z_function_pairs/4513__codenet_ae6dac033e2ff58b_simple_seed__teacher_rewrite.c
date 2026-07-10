/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4513
 * Dataset record id: teacher::codenet_ae6dac033e2ff58b_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae6dac033e2ff58b_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int expand_simple_neighbors(const char *map, unsigned char *vis, int h, int w, int x, int y) {
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int in = (nx >= 0 && ny >= 0 && nx < h && ny < w);
        int idx = in ? nx * w + ny : 0;
        if (in && map[idx] != 'X' && vis[idx] == 0) {
            vis[idx] = 1;
            ++added;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_simple_neighbors(const char *map, unsigned char *vis, int h, int w, int x, int y)
{
    const int32_t offx[4] = { 1, -1, 0, 0 };
    const int32_t offy[4] = { 0, 0, 1, -1 };

    int added = 0;
    int i = 0;
    while (i < 4) {
        size_t vl32 = __riscv_vsetvl_e32m1((size_t)(4 - i));

        vint32m1_t voffx = __riscv_vle32_v_i32m1(offx + i, vl32);
        vint32m1_t voffy = __riscv_vle32_v_i32m1(offy + i, vl32);

        vint32m1_t vnx = __riscv_vadd_vx_i32m1(voffx, (int32_t)x, vl32);
        vint32m1_t vny = __riscv_vadd_vx_i32m1(voffy, (int32_t)y, vl32);

        vbool32_t m_nx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, (int32_t)0, vl32);
        vbool32_t m_nx_lth = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)h, vl32);
        vbool32_t m_ny_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, (int32_t)0, vl32);
        vbool32_t m_ny_ltw = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)w, vl32);

        vbool32_t m_inb = __riscv_vmand_mm_b32(m_nx_ge0, m_nx_lth, vl32);
        m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_ge0, vl32);
        m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_ltw, vl32);

        vint32m1_t vrow = __riscv_vmul_vx_i32m1(vnx, (int32_t)w, vl32);
        vint32m1_t vidx_i32 = __riscv_vadd_vv_i32m1(vrow, vny, vl32);
        vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i32);

        size_t vl8 = __riscv_vsetvl_e8mf4(vl32);
        vuint8mf4_t vmap = __riscv_vluxei32_v_u8mf4_m(m_inb, (const uint8_t *)map, vidx, vl8);
        vbool32_t m_map_ok = __riscv_vmsne_vx_u8mf4_b32(vmap, (uint8_t)'X', vl8);

        vuint8mf4_t vvis = __riscv_vluxei32_v_u8mf4_m(m_inb, (const uint8_t *)vis, vidx, vl8);
        vbool32_t m_vis0 = __riscv_vmseq_vx_u8mf4_b32(vvis, (uint8_t)0, vl8);

        vbool32_t m_upd = __riscv_vmand_mm_b32(m_inb, m_map_ok, vl8);
        m_upd = __riscv_vmand_mm_b32(m_upd, m_vis0, vl8);

        vuint8mf4_t vone = __riscv_vmv_v_x_u8mf4((uint8_t)1, vl8);
        __riscv_vsuxei32_v_u8mf4_m(m_upd, (uint8_t *)vis, vidx, vone, vl8);

        added += (int)__riscv_vcpop_m_b32(m_upd, vl8);
        i += (int)vl32;
    }

    return added;
}
