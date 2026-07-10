/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4927
 * Dataset record id: teacher::codenet_c0b8d63ab09f5bbd_simple_seed::grounded_direct_v1
 * sample_id: codenet_c0b8d63ab09f5bbd_simple_seed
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
int relax_bfs_neighbors(int w, int h, const char *maze, int *d, int p, int inf)
{
    int x = p / h;
    int y = p % h;
    int base = d[p];
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int nw = x + (i == 0) - (i == 1);
        int nh = y + (i == 2) - (i == 3);
        int np = nw * h + nh;
        if (nw >= 0 && nw < w && nh >= 0 && nh < h && maze[np] != 'X' && d[np] == inf) {
            d[np] = base + 1;
            ++added;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int relax_bfs_neighbors(int w, int h, const char *maze, int *d, int p, int inf)
{
    int x = p / h;
    int y = p % h;
    const int next_dist = d[p] + 1;

    const int32_t dx[4] = { 1, -1, 0, 0 };
    const int32_t dy[4] = { 0, 0, 1, -1 };

    size_t vl = __riscv_vsetvl_e32m1(4);

    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);

    vint32m1_t vnw = __riscv_vadd_vx_i32m1(vdx, x, vl);
    vint32m1_t vnh = __riscv_vadd_vx_i32m1(vdy, y, vl);
    vint32m1_t vnp = __riscv_vadd_vv_i32m1(__riscv_vmul_vx_i32m1(vnw, h, vl), vnh, vl);

    vbool32_t m_in = __riscv_vmsge_vx_i32m1_b32(vnw, 0, vl);
    m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmslt_vx_i32m1_b32(vnw, w, vl), vl);
    m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmsge_vx_i32m1_b32(vnh, 0, vl), vl);
    m_in = __riscv_vmand_mm_b32(m_in, __riscv_vmslt_vx_i32m1_b32(vnh, h, vl), vl);

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    const vint32m1_t vnp_safe = __riscv_vmerge_vvm_i32m1(vzero, vnp, m_in, vl);

    const vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vnp_safe);
    const vuint32m1_t voff_d = __riscv_vmul_vx_u32m1(vidx, (uint32_t)sizeof(int32_t), vl);

    const size_t vl8 = __riscv_vsetvl_e8mf4(vl);
    const vuint8mf4_t vmaze = __riscv_vluxei32_v_u8mf4((const uint8_t *)maze, vidx, vl8);
    const vbool32_t m_open = __riscv_vmsne_vx_u8mf4_b32(vmaze, (uint8_t)'X', vl8);

    const vint32m1_t vd = __riscv_vluxei32_v_i32m1((const int32_t *)d, voff_d, vl);
    const vbool32_t m_inf = __riscv_vmseq_vx_i32m1_b32(vd, inf, vl);

    vbool32_t m_upd = __riscv_vmand_mm_b32(m_in, m_open, vl);
    m_upd = __riscv_vmand_mm_b32(m_upd, m_inf, vl);

    const vint32m1_t vnext = __riscv_vmv_v_x_i32m1(next_dist, vl);
    __riscv_vsuxei32_v_i32m1_m(m_upd, (int32_t *)d, voff_d, vnext, vl);

    return (int)__riscv_vcpop_m_b32(m_upd, vl);
}
