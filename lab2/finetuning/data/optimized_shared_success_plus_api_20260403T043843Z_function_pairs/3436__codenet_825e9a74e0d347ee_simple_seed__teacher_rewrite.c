/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3436
 * Dataset record id: teacher::codenet_825e9a74e0d347ee_simple_seed::grounded_direct_v1
 * sample_id: codenet_825e9a74e0d347ee_simple_seed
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
int bfs_expand_once(int x, int y, int w, int h, const char *ma, unsigned char *visited)
{
    int pushed = 0;
    int base = y * w + x;
    visited[base] = 1;
    for (int i = 0; i < 4; i++) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
            int nidx = ny * w + nx;
            if (ma[nidx] != 'X' && !visited[nidx]) {
                pushed++;
            }
        }
    }
    return pushed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bfs_expand_once(int x, int y, int w, int h, const char *ma, unsigned char *visited)
{
    int base = y * w + x;
    visited[base] = 1;

    int32_t dx[4] = { 1, -1, 0, 0 };
    int32_t dy[4] = { 0, 0, 1, -1 };

    size_t vl = __riscv_vsetvl_e32m1(4);
    vint32m1_t vdx = __riscv_vle32_v_i32m1(dx, vl);
    vint32m1_t vdy = __riscv_vle32_v_i32m1(dy, vl);

    vint32m1_t vx0 = __riscv_vmv_v_x_i32m1((int32_t)x, vl);
    vint32m1_t vy0 = __riscv_vmv_v_x_i32m1((int32_t)y, vl);
    vint32m1_t vnx = __riscv_vadd_vv_i32m1(vx0, vdx, vl);
    vint32m1_t vny = __riscv_vadd_vv_i32m1(vy0, vdy, vl);

    vbool32_t m_nx_ge0 = __riscv_vmsge_vx_i32m1_b32(vnx, 0, vl);
    vbool32_t m_nx_ltw = __riscv_vmslt_vx_i32m1_b32(vnx, w, vl);
    vbool32_t m_ny_ge0 = __riscv_vmsge_vx_i32m1_b32(vny, 0, vl);
    vbool32_t m_ny_lth = __riscv_vmslt_vx_i32m1_b32(vny, h, vl);
    vbool32_t m_in = __riscv_vmand_mm_b32(__riscv_vmand_mm_b32(m_nx_ge0, m_nx_ltw, vl),
                                          __riscv_vmand_mm_b32(m_ny_ge0, m_ny_lth, vl), vl);

    vint32m1_t vrow = __riscv_vmul_vx_i32m1(vny, w, vl);
    vint32m1_t vidx_i = __riscv_vadd_vv_i32m1(vrow, vnx, vl);
    vuint32m1_t vidx = __riscv_vreinterpret_v_i32m1_u32m1(vidx_i);

    const uint8_t *ma_u8 = (const uint8_t *)ma;
    const uint8_t *vis_u8 = (const uint8_t *)visited;
    vuint8mf4_t vma = __riscv_vluxei32_v_u8mf4_m(m_in, ma_u8, vidx, vl);
    vuint8mf4_t vvis = __riscv_vluxei32_v_u8mf4_m(m_in, vis_u8, vidx, vl);

    vbool32_t m_notx = __riscv_vmsne_vx_u8mf4_b32(vma, (uint8_t)'X', vl);
    vbool32_t m_unvis = __riscv_vmseq_vx_u8mf4_b32(vvis, 0, vl);
    vbool32_t m_push = __riscv_vmand_mm_b32(m_in, __riscv_vmand_mm_b32(m_notx, m_unvis, vl), vl);

    return (int)__riscv_vcpop_m_b32(m_push, vl);
}
