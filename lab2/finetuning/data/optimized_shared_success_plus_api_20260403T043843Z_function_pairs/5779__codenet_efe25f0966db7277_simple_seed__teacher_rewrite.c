/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5779
 * Dataset record id: teacher::codenet_efe25f0966db7277_simple_seed::grounded_direct_v1
 * sample_id: codenet_efe25f0966db7277_simple_seed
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
void expand_maze_neighbors(int idx, int h, int w, const char *maze, int *d) {
    int x = idx / w;
    int y = idx - x * w;
    for (int i = 0; i < 4; i++) {
        int dx = x + (i == 0) - (i == 1);
        int dy = y + (i == 2) - (i == 3);
        int nidx = dx * w + dy;
        if (dx >= 0 && dx < h && dy >= 0 && dy < w && maze[nidx] != 'X' && d[nidx] < 0) {
            d[nidx] = d[idx] + 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void expand_maze_neighbors(int idx, int h, int w, const char *maze, int *d)
{
    int x = idx / w;
    int y = idx - x * w;

    const int32_t off_dx[4] = { 1, -1, 0, 0 };
    const int32_t off_dy[4] = { 0, 0, 1, -1 };
    const int next = d[idx] + 1;

    size_t base = 0;
    while (base < 4) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(4 - base));

        vint32m4_t vx = __riscv_vmv_v_x_i32m4((int32_t)x, vl);
        vint32m4_t vy = __riscv_vmv_v_x_i32m4((int32_t)y, vl);

        vint32m4_t vdx = __riscv_vadd_vv_i32m4(vx, __riscv_vle32_v_i32m4(off_dx + base, vl), vl);
        vint32m4_t vdy = __riscv_vadd_vv_i32m4(vy, __riscv_vle32_v_i32m4(off_dy + base, vl), vl);
        vint32m4_t vnidx = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vdx, (int32_t)w, vl), vdy, vl);

        vbool8_t m_inx = __riscv_vmsge_vx_i32m4_b8(vdx, 0, vl);
        m_inx = __riscv_vmand_mm_b8(m_inx, __riscv_vmslt_vx_i32m4_b8(vdx, (int32_t)h, vl), vl);

        vbool8_t m_iny = __riscv_vmsge_vx_i32m4_b8(vdy, 0, vl);
        m_iny = __riscv_vmand_mm_b8(m_iny, __riscv_vmslt_vx_i32m4_b8(vdy, (int32_t)w, vl), vl);

        vbool8_t m_in = __riscv_vmand_mm_b8(m_inx, m_iny, vl);

        vuint32m4_t vidx = __riscv_vreinterpret_v_i32m4_u32m4(vnidx);
        vuint32m4_t vidx_bytes = __riscv_vsll_vx_u32m4(vidx, 2, vl);

        vint8m1_t vmch = __riscv_vloxei32_v_i8m1_m(m_in, (const signed char *)maze, vidx, vl);
        vbool8_t m_notx = __riscv_vmsne_vx_i8m1_b8(vmch, (signed char)'X', vl);

        vint32m4_t vdval = __riscv_vloxei32_v_i32m4_m(m_in, (const int *)d, vidx_bytes, vl);
        vbool8_t m_dneg = __riscv_vmslt_vx_i32m4_b8(vdval, 0, vl);

        vbool8_t m_store = __riscv_vmand_mm_b8(m_in, m_notx, vl);
        m_store = __riscv_vmand_mm_b8(m_store, m_dneg, vl);

        __riscv_vsuxei32_v_i32m4_m(m_store, d, vidx_bytes, __riscv_vmv_v_x_i32m4(next, vl), vl);

        base += vl;
    }
}
