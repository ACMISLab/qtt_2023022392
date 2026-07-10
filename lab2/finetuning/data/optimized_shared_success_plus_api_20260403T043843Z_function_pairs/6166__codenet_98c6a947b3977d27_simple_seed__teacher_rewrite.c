/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6166
 * Dataset record id: teacher::codenet_98c6a947b3977d27_simple_seed::whitelist_strict_v1
 * sample_id: codenet_98c6a947b3977d27_simple_seed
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
void dropStones(int rows, int (*restrict board)[5]) {
    for (int w = 0; w < 5; ++w) {
        int write = rows - 1;
        for (int h = rows - 1; h > 0; --h) {
            int v = board[h][w];
            if (v != 0) {
                board[write][w] = v;
                --write;
            }
        }
        for (int h = write; h > 0; --h) {
            board[h][w] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void dropStones(int rows, int (*restrict board)[5])
{
    if (rows <= 1) return;

    size_t vl = __riscv_vsetvl_e32m2(5);
    const uint32_t col_init[5] = {0u, 1u, 2u, 3u, 4u};
    vuint32m2_t vcol = __riscv_vle32_v_u32m2(col_init, vl);

    vint32m2_t vwrite = __riscv_vmv_v_x_i32m2(rows - 1, vl);
    int32_t *base = (int32_t *)board;

    for (int h = rows - 1; h > 0; --h) {
        vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&board[h][0], vl);
        vbool16_t nz = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);

        vuint32m2_t vwrite_u = __riscv_vreinterpret_v_i32m2_u32m2(vwrite);
        vuint32m2_t vidx = __riscv_vadd_vv_u32m2(__riscv_vmul_vx_u32m2(vwrite_u, 5u, vl), vcol, vl);
        vidx = __riscv_vmul_vx_u32m2(vidx, 4u, vl);
        __riscv_vsuxei32_v_i32m2_m(nz, base, vidx, vrow, vl);

        vint32m2_t vdec = __riscv_vmv_v_x_i32m2(0, vl);
        vdec = __riscv_vmerge_vxm_i32m2(vdec, 1, nz, vl);
        vwrite = __riscv_vsub_vv_i32m2(vwrite, vdec, vl);
    }

    int32_t write[5];
    __riscv_vse32_v_i32m2(write, vwrite, vl);

    int max_write = write[0];
    for (int w = 1; w < 5; ++w) {
        if (write[w] > max_write) max_write = write[w];
    }
    if (max_write <= 0) return;

    for (int h = 1; h <= max_write; ++h) {
        vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&board[h][0], vl);
        vint32m2_t vh = __riscv_vmv_v_x_i32m2(h, vl);
        vbool16_t m = __riscv_vmsle_vv_i32m2_b16(vh, vwrite, vl);
        vrow = __riscv_vmerge_vxm_i32m2(vrow, 0, m, vl);
        __riscv_vse32_v_i32m2((int32_t *)&board[h][0], vrow, vl);
    }
}
