/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2810
 * Dataset record id: teacher::codenet_6758370376d4002b_simple_seed::grounded_direct_v1
 * sample_id: codenet_6758370376d4002b_simple_seed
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
int mark_walkable_neighbors(const char *map, unsigned char *vis, int rows, int cols, int pos)
{
    int x = pos / cols;
    int y = pos - x * cols;
    int added = 0;
    for (int i = 0; i < 4; ++i) {
        int tx = x + (i == 0) - (i == 1);
        int ty = y + (i == 2) - (i == 3);
        if ((unsigned)tx < (unsigned)rows && (unsigned)ty < (unsigned)cols && map[tx * cols + ty] != 'X' && vis[tx * cols + ty] == 0) {
            vis[tx * cols + ty] = 1;
            added += 1;
        }
    }
    return added;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_walkable_neighbors(const char *map, unsigned char *vis, int rows, int cols, int pos)
{
    int x = pos / cols;
    int y = pos - x * cols;

    const size_t vl = __riscv_vsetvl_e32m4(4);

    const int32_t dx_arr[4] = {1, -1, 0, 0};
    const int32_t dy_arr[4] = {0, 0, 1, -1};

    vint32m4_t vdx = __riscv_vle32_v_i32m4(dx_arr, vl);
    vint32m4_t vdy = __riscv_vle32_v_i32m4(dy_arr, vl);

    vint32m4_t vx = __riscv_vmv_v_x_i32m4(x, vl);
    vint32m4_t vy = __riscv_vmv_v_x_i32m4(y, vl);

    vint32m4_t vtx = __riscv_vadd_vv_i32m4(vx, vdx, vl);
    vint32m4_t vty = __riscv_vadd_vv_i32m4(vy, vdy, vl);

    vbool8_t m_tx_ge0 = __riscv_vmsge_vx_i32m4_b8(vtx, 0, vl);
    vbool8_t m_tx_lt = __riscv_vmslt_vx_i32m4_b8(vtx, rows, vl);
    vbool8_t m_ty_ge0 = __riscv_vmsge_vx_i32m4_b8(vty, 0, vl);
    vbool8_t m_ty_lt = __riscv_vmslt_vx_i32m4_b8(vty, cols, vl);

    vbool8_t m_bounds = __riscv_vmand_mm_b8(__riscv_vmand_mm_b8(m_tx_ge0, m_tx_lt, vl),
                                            __riscv_vmand_mm_b8(m_ty_ge0, m_ty_lt, vl),
                                            vl);

    vint32m4_t v_idx = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vtx, cols, vl), vty, vl);
    vuint32m4_t v_idx_u = __riscv_vreinterpret_v_i32m4_u32m4(v_idx);

    vint8m1_t v_map = __riscv_vloxei32_v_i8m1_m(m_bounds, (const int8_t *)map, v_idx_u, vl);
    vuint8m1_t v_vis = __riscv_vloxei32_v_u8m1_m(m_bounds, (const uint8_t *)vis, v_idx_u, vl);

    vbool8_t m_map_ok = __riscv_vmsne_vx_i8m1_b8(v_map, 'X', vl);
    vbool8_t m_vis_ok = __riscv_vmseq_vx_u8m1_b8(v_vis, 0, vl);

    vbool8_t m_do = __riscv_vmand_mm_b8(m_bounds, m_map_ok, vl);
    m_do = __riscv_vmand_mm_b8(m_do, m_vis_ok, vl);

    vuint8m1_t v_one = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
    __riscv_vsoxei32_v_u8m1_m(m_do, (uint8_t *)vis, v_idx_u, v_one, vl);

    return (int)__riscv_vcpop_m_b8(m_do, vl);
}
