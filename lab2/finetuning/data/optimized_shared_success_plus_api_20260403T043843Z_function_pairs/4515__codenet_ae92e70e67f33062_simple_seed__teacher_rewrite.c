/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4515
 * Dataset record id: teacher::codenet_ae92e70e67f33062_simple_seed::grounded_direct_v1
 * sample_id: codenet_ae92e70e67f33062_simple_seed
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
int bfs_relax4_step(const char *map, int *d, int w, int h, int p, int target) {
    int x = p % w;
    int y = p / w;
    for (int k = 0; k < 4; k++) {
        int nx = x + (k == 0) - (k == 1);
        int ny = y + (k == 2) - (k == 3);
        int nidx = ny * w + nx;
        if (0 <= nx && nx < w && 0 <= ny && ny < h && map[nidx] != 'X' && d[nidx] < 0) d[nidx] = d[p] + 1;
    }
    return d[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_relax4_step(const char *map, int *d, int w, int h, int p, int target)
{
    const int x = p % w;
    const int y = p / w;
    const int dp1 = d[p] + 1;

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    int i = 0;
    while (i < 4) {
        size_t vl32 = __riscv_vsetvl_e32m1((size_t)(4 - i));

        vint32m1_t vdx = __riscv_vle32_v_i32m1(dx + i, vl32);
        vint32m1_t vdy = __riscv_vle32_v_i32m1(dy + i, vl32);

        vint32m1_t vnx = __riscv_vadd_vx_i32m1(vdx, (int32_t)x, vl32);
        vint32m1_t vny = __riscv_vadd_vx_i32m1(vdy, (int32_t)y, vl32);

        vbool32_t m_nx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, (int32_t)0, vl32);
        vbool32_t m_nx_ltw = __riscv_vmslt_vx_i32m1_b32(vnx, (int32_t)w, vl32);
        vbool32_t m_ny_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, (int32_t)0, vl32);
        vbool32_t m_ny_lth = __riscv_vmslt_vx_i32m1_b32(vny, (int32_t)h, vl32);

        vbool32_t m_inb = __riscv_vmand_mm_b32(m_nx_ge0, m_nx_ltw, vl32);
        m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_ge0, vl32);
        m_inb = __riscv_vmand_mm_b32(m_inb, m_ny_lth, vl32);

        vint32m1_t vrow = __riscv_vmul_vx_i32m1(vny, (int32_t)w, vl32);
        vint32m1_t vidx_i32 = __riscv_vadd_vv_i32m1(vrow, vnx, vl32);

        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl32);
        const vint32m1_t idx_safe_i32 = __riscv_vmerge_vvm_i32m1(vzero, vidx_i32, m_inb, vl32);
        const vuint32m1_t idx_safe_u32 = __riscv_vreinterpret_v_i32m1_u32m1(idx_safe_i32);

        size_t vl8 = __riscv_vsetvl_e8mf4(vl32);
        vuint8mf4_t vch = __riscv_vluxei32_v_u8mf4_m(m_inb, (const uint8_t *)map, idx_safe_u32, vl8);
        vbool32_t m_not_x = __riscv_vmsne_vx_u8mf4_b32(vch, (uint8_t)'X', vl8);

        vuint32m1_t off_bytes = __riscv_vsll_vx_u32m1(idx_safe_u32, 2, vl32);
        vint32m1_t vdist = __riscv_vluxei32_v_i32m1((const int32_t *)d, off_bytes, vl32);
        vbool32_t m_unvis = __riscv_vmslt_vx_i32m1_b32(vdist, (int32_t)0, vl32);

        vbool32_t m_upd = __riscv_vmand_mm_b32(m_inb, m_not_x, vl32);
        m_upd = __riscv_vmand_mm_b32(m_upd, m_unvis, vl32);

        vint32m1_t vnew = __riscv_vmv_v_x_i32m1((int32_t)dp1, vl32);
        __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)d, off_bytes, vnew, vl32);

        i += (int)vl32;
    }

    return d[target];
}
