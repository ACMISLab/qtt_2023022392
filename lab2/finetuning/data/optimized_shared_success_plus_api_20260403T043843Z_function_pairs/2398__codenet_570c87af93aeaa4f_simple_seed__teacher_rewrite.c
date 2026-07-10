/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2398
 * Dataset record id: teacher::codenet_570c87af93aeaa4f_simple_seed::grounded_direct_v1
 * sample_id: codenet_570c87af93aeaa4f_simple_seed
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
_Bool pazzle_fall_step(int H, int W, int *restrict pazzle)
{
    _Bool flg = 0;
    for (int i = 0; i < H - 1; ++i) {
        int row = i * W;
        int next_row = row + W;
        for (int j = 0; j < W; ++j) {
            int top = pazzle[row + j];
            int bottom = pazzle[next_row + j];
            int move = (bottom == -1 && top != -1);
            pazzle[row + j] = move ? bottom : top;
            pazzle[next_row + j] = move ? top : bottom;
            flg |= (_Bool)move;
        }
    }
    return flg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool pazzle_fall_step(int H, int W, int *restrict pazzle)
{
    _Bool flg = 0;
    if (H <= 1 || W <= 0) {
        return flg;
    }

    int any = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);

    for (int i = 0; i < H - 1; ++i) {
        int *top_row = pazzle + i * W;
        int *bot_row = top_row + W;

        for (int j = 0; j < W; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(W - j));

            vint32m1_t vtop = __riscv_vle32_v_i32m1((const int32_t *)(top_row + j), vl);
            vint32m1_t vbot = __riscv_vle32_v_i32m1((const int32_t *)(bot_row + j), vl);

            vbool32_t bot_empty = __riscv_vmseq_vx_i32m1_b32(vbot, -1, vl);
            vbool32_t top_nonempty = __riscv_vmsne_vx_i32m1_b32(vtop, -1, vl);
            vbool32_t move_mask = __riscv_vmand_mm_b32(bot_empty, top_nonempty, vl);

            vint32m1_t vtop_new = __riscv_vmerge_vxm_i32m1(vtop, -1, move_mask, vl);
            vint32m1_t vbot_new = __riscv_vmerge_vvm_i32m1(vbot, vtop, move_mask, vl);

            __riscv_vse32_v_i32m1((int32_t *)(top_row + j), vtop_new, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bot_row + j), vbot_new, vl);

            vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, move_mask, vl);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vone, vzero, vl);

            int32_t tmp = 0;
            __riscv_vse32_v_i32m1(&tmp, vsum, vl1);
            any |= (tmp != 0);

            j += (int)vl;
        }
    }

    flg = (_Bool)any;
    return flg;
}
