/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2258
 * Dataset record id: teacher::codenet_51c47d24741886d9_simple_seed::grounded_direct_v1
 * sample_id: codenet_51c47d24741886d9_simple_seed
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
int expand_maze_cell(const char *maze, int *d, int w, int h, int x, int y)
{
    int i;
    int updates = 0;
    int base = d[y * w + x] + 1;
    for (i = 0; i < 4; ++i) {
        int nx = x + (i == 0) - (i == 1);
        int ny = y + (i == 2) - (i == 3);
        int ni = ny * w + nx;
        if (nx >= 0 && nx < w && ny >= 0 && ny < h && maze[ni] != 'X' && d[ni] > base) {
            d[ni] = base;
            updates += 1;
        }
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_maze_cell(const char *maze, int *d, int w, int h, int x, int y)
{
    int base = d[y * w + x] + 1;

    int32_t dx_arr[4] = {1, -1, 0, 0};
    int32_t dy_arr[4] = {0, 0, 1, -1};

    size_t vl = __riscv_vsetvl_e32m4(4);
    vint32m4_t vdx = __riscv_vle32_v_i32m4(dx_arr, vl);
    vint32m4_t vdy = __riscv_vle32_v_i32m4(dy_arr, vl);

    vint32m4_t vx0 = __riscv_vmv_v_x_i32m4((int32_t)x, vl);
    vint32m4_t vy0 = __riscv_vmv_v_x_i32m4((int32_t)y, vl);

    vint32m4_t vnx = __riscv_vadd_vv_i32m4(vx0, vdx, vl);
    vint32m4_t vny = __riscv_vadd_vv_i32m4(vy0, vdy, vl);

    vbool8_t mx_ge0 = __riscv_vmsge_vx_i32m4_b8(vnx, 0, vl);
    vbool8_t mx_ltw = __riscv_vmslt_vx_i32m4_b8(vnx, w, vl);
    vbool8_t my_ge0 = __riscv_vmsge_vx_i32m4_b8(vny, 0, vl);
    vbool8_t my_lth = __riscv_vmslt_vx_i32m4_b8(vny, h, vl);

    vbool8_t inb = __riscv_vmand_mm_b8(__riscv_vmand_mm_b8(mx_ge0, mx_ltw, vl),
                                       __riscv_vmand_mm_b8(my_ge0, my_lth, vl), vl);

    vint32m4_t vni = __riscv_vadd_vv_i32m4(__riscv_vmul_vx_i32m4(vny, (int32_t)w, vl), vnx, vl);
    vuint32m4_t idx = __riscv_vreinterpret_v_i32m4_u32m4(vni);

    vuint8m1_t mz = __riscv_vluxei32_v_u8m1_m(inb, (const uint8_t *)maze, idx, vl);
    vbool8_t not_x = __riscv_vmsne_vx_u8m1_b8(mz, (uint8_t)'X', vl);
    vbool8_t ok = __riscv_vmand_mm_b8(inb, not_x, vl);

    vuint32m4_t didx = __riscv_vsll_vx_u32m4(idx, 2, vl);
    vint32m4_t dv = __riscv_vluxei32_v_i32m4_m(ok, (const int *)d, didx, vl);

    vbool8_t gt = __riscv_vmsgt_vx_i32m4_b8(dv, base, vl);
    vbool8_t upd = __riscv_vmand_mm_b8(ok, gt, vl);

    __riscv_vsuxei32_v_i32m4_m(upd, (int *)d, didx, __riscv_vmv_v_x_i32m4((int32_t)base, vl), vl);

    return (int)__riscv_vcpop_m_b8(upd, vl);
}
