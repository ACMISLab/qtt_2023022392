/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0620
 * Dataset record id: teacher::codenet_01344518a396b747_simple_seed::grounded_direct_v1
 * sample_id: codenet_01344518a396b747_simple_seed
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
void fall(int h, int data[restrict static 30][30]) {
    for (int k = 0; k < h; ++k) {
        for (int i = h - 1; i >= 1; --i) {
            for (int j = 0; j < 5; ++j) {
                int cur = data[i][j];
                int up = data[i - 1][j];
                int move = (cur == -1);
                data[i][j] = move ? up : cur;
                data[i - 1][j] = move ? cur : up;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int h, int data[restrict static 30][30])
{
    size_t vl5 = __riscv_vsetvl_e32m1((size_t)5);
    for (int k = 0; k < h; ++k) {
        for (int i = h - 1; i >= 1; --i) {
            int32_t *curp = (int32_t *)&data[i][0];
            int32_t *upp = (int32_t *)&data[i - 1][0];

            vint32m1_t cur_v = __riscv_vle32_v_i32m1(curp, vl5);
            vint32m1_t up_v = __riscv_vle32_v_i32m1(upp, vl5);

            vbool32_t move_m = __riscv_vmseq_vx_i32m1_b32(cur_v, (int32_t)-1, vl5);

            vint32m1_t new_cur = __riscv_vmerge_vvm_i32m1(cur_v, up_v, move_m, vl5);
            vint32m1_t new_up = __riscv_vmerge_vvm_i32m1(up_v, cur_v, move_m, vl5);

            __riscv_vse32_v_i32m1(curp, new_cur, vl5);
            __riscv_vse32_v_i32m1(upp, new_up, vl5);
        }
    }
}
