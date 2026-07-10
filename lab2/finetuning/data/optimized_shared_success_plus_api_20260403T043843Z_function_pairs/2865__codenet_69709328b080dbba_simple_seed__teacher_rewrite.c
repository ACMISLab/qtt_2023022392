/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2865
 * Dataset record id: teacher::codenet_69709328b080dbba_simple_seed::grounded_direct_v1
 * sample_id: codenet_69709328b080dbba_simple_seed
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
void moveBlocks(int h, int *restrict field) {
    for (int i = 0; i < h - 1; ++i) {
        int row = i * 5;
        int next_row = row + 5;
        for (int j = 0; j < 5; ++j) {
            int src = field[row + j];
            int dst = field[next_row + j];
            int can_move = (dst == 0);
            field[next_row + j] = can_move ? src : dst;
            field[row + j] = can_move ? 0 : src;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void moveBlocks(int h, int *restrict field)
{
    const size_t vl = __riscv_vsetvl_e32m1((size_t)5);
    int32_t *p_row = (int32_t *)field;
    int32_t *p_next = p_row + 5;

    for (int i = 0; i < h - 1; ++i) {
        vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)p_row, vl);
        vint32m1_t vdst = __riscv_vle32_v_i32m1((const int32_t *)p_next, vl);

        vbool32_t can_move = __riscv_vmseq_vx_i32m1_b32(vdst, 0, vl);

        vint32m1_t vnext = __riscv_vmerge_vvm_i32m1(vdst, vsrc, can_move, vl);
        vint32m1_t vrow = __riscv_vmerge_vxm_i32m1(vsrc, 0, can_move, vl);

        __riscv_vse32_v_i32m1(p_next, vnext, vl);
        __riscv_vse32_v_i32m1(p_row, vrow, vl);

        p_row += 5;
        p_next += 5;
    }
}
