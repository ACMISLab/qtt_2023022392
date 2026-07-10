/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5905
 * Dataset record id: teacher::codenet_fa7543d8ff3a5de0_simple_seed::grounded_direct_v1
 * sample_id: codenet_fa7543d8ff3a5de0_simple_seed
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
                board[h][w] = (write == h) ? v : 0;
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
    if (vl != 5) {
        for (int w = 0; w < 5; ++w) {
            int write = rows - 1;
            for (int h = rows - 1; h > 0; --h) {
                int v = board[h][w];
                if (v != 0) {
                    board[write][w] = v;
                    board[h][w] = (write == h) ? v : 0;
                    --write;
                }
            }
            for (int h = write; h > 0; --h) {
                board[h][w] = 0;
            }
        }
        return;
    }

    int32_t *base = (int32_t *)&board[0][0];
    vuint32m2_t vwrite = __riscv_vmv_v_x_u32m2((unsigned int)(rows - 1), vl);
    vuint32m2_t vcol = __riscv_vid_v_u32m2(vl);
    vint32m2_t vzero = __riscv_vmv_v_x_i32m2(0, vl);

    for (int h = rows - 1; h > 0; --h) {
        vint32m2_t vrow = __riscv_vle32_v_i32m2((const int32_t *)&board[h][0], vl);
        vbool16_t mnz = __riscv_vmsne_vx_i32m2_b16(vrow, 0, vl);

        vuint32m2_t vindex = __riscv_vmul_vx_u32m2(vwrite, 5, vl);
        vindex = __riscv_vadd_vv_u32m2(vindex, vcol, vl);
        vindex = __riscv_vsll_vx_u32m2(vindex, 2, vl);

        __riscv_vsuxei32_v_i32m2_m(mnz, base, vindex, vrow, vl);

        vbool16_t mwneq = __riscv_vmsne_vx_u32m2_b16(vwrite, (unsigned int)h, vl);
        vbool16_t mmove = __riscv_vmand_mm_b16(mnz, mwneq, vl);
        __riscv_vse32_v_i32m2_m(mmove, (int32_t *)&board[h][0], vzero, vl);

        vwrite = __riscv_vsub_vx_u32m2_m(mnz, vwrite, 1u, vl);
    }
}
