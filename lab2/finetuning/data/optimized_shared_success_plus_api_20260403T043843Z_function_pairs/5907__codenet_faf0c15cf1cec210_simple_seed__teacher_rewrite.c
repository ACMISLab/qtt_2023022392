/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5907
 * Dataset record id: teacher::codenet_faf0c15cf1cec210_simple_seed::grounded_direct_v1
 * sample_id: codenet_faf0c15cf1cec210_simple_seed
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
int expand_neighbors_step(int row, int col, const char *map, int *d, int nowX, int nowY) {
    if (nowX < 0 || nowY < 0 || nowX >= row || nowY >= col) {
        return -1;
    }

    int base = nowX * col + nowY;
    int updated = 0;

    for (int i = 0; i < 4; ++i) {
        int nextX = nowX + (i == 1) - (i == 0);
        int nextY = nowY + (i == 3) - (i == 2);

        if (nextX >= 0 && nextY >= 0 && nextX < row && nextY < col) {
            int idx = nextX * col + nextY;
            if (map[idx] != 'X' && d[idx] == 0) {
                d[idx] = d[base] + 1;
                ++updated;
            }
        }
    }

    return updated > 0 ? updated : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_neighbors_step(int row, int col, const char *map, int *d, int nowX, int nowY)
{
    if (nowX < 0 || nowY < 0 || nowX >= row || nowY >= col) {
        return -1;
    }

    const int base = nowX * col + nowY;
    const int newv = d[base] + 1;

    const int32_t dx[4] = { -1, 1, 0, 0 };
    const int32_t dy[4] = { 0, 0, -1, 1 };
    const size_t vl = __riscv_vsetvl_e32m4(4);

    const vint32m4_t vdx = __riscv_vle32_v_i32m4(dx, vl);
    const vint32m4_t vdy = __riscv_vle32_v_i32m4(dy, vl);
    const vint32m4_t vnextX = __riscv_vadd_vx_i32m4(vdx, nowX, vl);
    const vint32m4_t vnextY = __riscv_vadd_vx_i32m4(vdy, nowY, vl);

    vbool8_t inb = __riscv_vmsge_vx_i32m4_b8(vnextX, 0, vl);
    inb = __riscv_vmand_mm_b8(inb, __riscv_vmslt_vx_i32m4_b8(vnextX, row, vl), vl);
    inb = __riscv_vmand_mm_b8(inb, __riscv_vmsge_vx_i32m4_b8(vnextY, 0, vl), vl);
    inb = __riscv_vmand_mm_b8(inb, __riscv_vmslt_vx_i32m4_b8(vnextY, col, vl), vl);

    const vint32m4_t vidx_elem_s =
        __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vnextX, col, vl), vnextY, vl);
    const vuint32m4_t vidx_elem = __riscv_vreinterpret_v_i32m4_u32m4(vidx_elem_s);
    const vuint32m4_t vidx_d = __riscv_vsll_vx_u32m4(vidx_elem, 2, vl);

    const vuint8m1_t vmap =
        __riscv_vluxei32_v_u8m1_m(inb, (const unsigned char *)map, vidx_elem, vl);
    const vint32m4_t vdval = __riscv_vluxei32_v_i32m4_m(inb, d, vidx_d, vl);

    vbool8_t update =
        __riscv_vmand_mm_b8(inb, __riscv_vmsne_vx_u8m1_b8(vmap, (uint8_t)'X', vl), vl);
    update = __riscv_vmand_mm_b8(update, __riscv_vmseq_vx_i32m4_b8(vdval, 0, vl), vl);

    const vint32m4_t vnewv = __riscv_vmv_v_x_i32m4(newv, vl);
    __riscv_vsuxei32_v_i32m4_m(update, d, vidx_d, vnewv, vl);

    const int updated = (int)__riscv_vcpop_m_b8(update, vl);
    return updated > 0 ? updated : -1;
}
