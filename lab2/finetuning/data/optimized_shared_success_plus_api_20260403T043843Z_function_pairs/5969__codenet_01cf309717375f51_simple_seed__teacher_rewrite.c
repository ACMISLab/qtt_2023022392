/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5969
 * Dataset record id: teacher::codenet_01cf309717375f51_simple_seed::whitelist_strict_v1
 * sample_id: codenet_01cf309717375f51_simple_seed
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
void stabilize_stone_columns(int *restrict stone, int rows, int cols, int score, int *restrict ret, int *restrict loop) {
    int flg;
    do {
        flg = 0;
        for (int i = 0; i < rows - 1; ++i) {
            for (int j = 0; j < cols; ++j) {
                int top_idx = i * cols + j;
                int bottom_idx = top_idx + cols;
                int top = stone[top_idx];
                int bottom = stone[bottom_idx];
                int cond = top > bottom;
                stone[top_idx] = cond ? bottom : top;
                stone[bottom_idx] = cond ? top : bottom;
                flg |= cond;
            }
        }
    } while (flg);
    *ret += score;
    (*loop)++;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void stabilize_stone_columns(int *restrict stone, int rows, int cols, int score, int *restrict ret, int *restrict loop)
{
    if (rows <= 1 || cols <= 0) {
        *ret += score;
        (*loop)++;
        return;
    }

    const size_t ncols = (size_t)cols;
    const size_t vlmax = __riscv_vsetvl_e32m1(ncols);

    int flg;
    do {
        vint32m1_t any = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < rows - 1; ++i) {
            int32_t *top_row = (int32_t *)(stone + (size_t)i * ncols);
            int32_t *bot_row = top_row + ncols;

            for (size_t j = 0; j < ncols;) {
                size_t vl = __riscv_vsetvl_e32m1(ncols - j);

                vint32m1_t vtop = __riscv_vle32_v_i32m1(top_row + j, vl);
                vint32m1_t vbot = __riscv_vle32_v_i32m1(bot_row + j, vl);

                vbool32_t swap = __riscv_vmslt_vv_i32m1_b32(vbot, vtop, vl);

                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vo = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vcond = __riscv_vmerge_vvm_i32m1(vz, vo, swap, vl);
                any = __riscv_vor_vv_i32m1(any, vcond, vl);

                vint32m1_t vnew_top = __riscv_vmerge_vvm_i32m1(vtop, vbot, swap, vl);
                vint32m1_t vnew_bot = __riscv_vmerge_vvm_i32m1(vbot, vtop, swap, vl);

                __riscv_vse32_v_i32m1(top_row + j, vnew_top, vl);
                __riscv_vse32_v_i32m1(bot_row + j, vnew_bot, vl);

                j += vl;
            }
        }

        size_t vlr = __riscv_vsetvl_e32m1(vlmax);
        vint32m1_t vacc0 = __riscv_vmv_v_x_i32m1(0, vlr);
        vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(any, vacc0, vlr);
        flg = (__riscv_vmv_x_s_i32m1_i32(vsum) != 0);
    } while (flg);

    *ret += score;
    (*loop)++;
}
