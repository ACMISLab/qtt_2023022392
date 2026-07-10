/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2517
 * Dataset record id: teacher::codenet_5ae43046260b5561_simple_seed::grounded_direct_v1
 * sample_id: codenet_5ae43046260b5561_simple_seed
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
void fall(int h, int (*restrict map)[5]) {
    for (int pass = 0; pass < h; ++pass) {
        for (int i = h - 1; i > 0; --i) {
            for (int j = 0; j < 5; ++j) {
                int below = map[i][j];
                int above = map[i - 1][j];
                int move = (below == -1);
                map[i][j] = move ? above : below;
                map[i - 1][j] = move ? -1 : above;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int h, int (*restrict map)[5])
{
    for (int pass = 0; pass < h; ++pass) {
        for (int i = h - 1; i > 0; --i) {
            __INT32_TYPE__ *below_row = (__INT32_TYPE__ *)&map[i][0];
            __INT32_TYPE__ *above_row = (__INT32_TYPE__ *)&map[i - 1][0];

            size_t vl = __riscv_vsetvl_e32m1((size_t)5);
            {
                vint32m1_t vbelow =
                    __riscv_vle32_v_i32m1((const __INT32_TYPE__ *)below_row, vl);
                vint32m1_t vabove =
                    __riscv_vle32_v_i32m1((const __INT32_TYPE__ *)above_row, vl);

                vbool32_t move = __riscv_vmseq_vx_i32m1_b32(vbelow, -1, vl);

                vint32m1_t new_below = __riscv_vmerge_vvm_i32m1(vbelow, vabove, move, vl);
                vint32m1_t new_above = __riscv_vmerge_vxm_i32m1(vabove, -1, move, vl);

                __riscv_vse32_v_i32m1((__INT32_TYPE__ *)below_row, new_below, vl);
                __riscv_vse32_v_i32m1((__INT32_TYPE__ *)above_row, new_above, vl);
            }

            if (vl < 5) {
                size_t tail = (size_t)5 - vl;
                size_t vlt = __riscv_vsetvl_e32m1(tail);

                vint32m1_t vbelow =
                    __riscv_vle32_v_i32m1((const __INT32_TYPE__ *)(below_row + vl), vlt);
                vint32m1_t vabove =
                    __riscv_vle32_v_i32m1((const __INT32_TYPE__ *)(above_row + vl), vlt);

                vbool32_t move = __riscv_vmseq_vx_i32m1_b32(vbelow, -1, vlt);

                vint32m1_t new_below =
                    __riscv_vmerge_vvm_i32m1(vbelow, vabove, move, vlt);
                vint32m1_t new_above = __riscv_vmerge_vxm_i32m1(vabove, -1, move, vlt);

                __riscv_vse32_v_i32m1((__INT32_TYPE__ *)(below_row + vl), new_below, vlt);
                __riscv_vse32_v_i32m1((__INT32_TYPE__ *)(above_row + vl), new_above, vlt);
            }
        }
    }
}
