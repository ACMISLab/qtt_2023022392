/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2320
 * Dataset record id: teacher::codenet_542571e9539df3d8_simple_seed::grounded_direct_v1
 * sample_id: codenet_542571e9539df3d8_simple_seed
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
void fill_board_ranges(int *restrict board, unsigned int cols, const unsigned int (*restrict disps)[2], unsigned int disp_count) {
    for (unsigned int i = 0; i < disp_count; ++i) {
        unsigned int begin = disps[i][0];
        unsigned int end = disps[i][1];
        for (unsigned int j = begin; j < end; ++j) {
            board[i * cols + j] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_board_ranges(int *restrict board, unsigned int cols, const unsigned int (*restrict disps)[2], unsigned int disp_count)
{
    for (unsigned int i = 0; i < disp_count; ++i) {
        unsigned int begin = disps[i][0];
        unsigned int end = disps[i][1];
        if (begin >= end) continue;

        size_t remaining = (size_t)(end - begin);
        int32_t *p = (int32_t *)(board + (i * cols + begin));

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vse32_v_i32m1(p, v, vl);
            p += vl;
            remaining -= vl;
        }
    }
}
