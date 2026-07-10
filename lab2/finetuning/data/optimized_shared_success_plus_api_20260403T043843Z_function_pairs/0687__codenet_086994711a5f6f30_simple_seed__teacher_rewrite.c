/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0687
 * Dataset record id: teacher::codenet_086994711a5f6f30_simple_seed::grounded_direct_v1
 * sample_id: codenet_086994711a5f6f30_simple_seed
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
void mark_disps_on_board(int *restrict board, uint32_t board_cols, const uint32_t (*restrict disps)[2], uint32_t disps_count) {
    for (uint32_t i = 0; i < disps_count; ++i) {
        uint32_t begin = disps[i][0];
        uint32_t end = disps[i][1];
        int *restrict row = board + i * board_cols;
        for (uint32_t j = begin; j < end; ++j) {
            row[j] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_disps_on_board(int *restrict board, uint32_t board_cols, const uint32_t (*restrict disps)[2], uint32_t disps_count)
{
    for (uint32_t i = 0; i < disps_count; ++i) {
        uint32_t begin = disps[i][0];
        uint32_t end = disps[i][1];
        int *restrict row = board + (uint32_t)(i * board_cols);

        uint32_t j = begin;
        while (j < end) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(end - j));
            vint32m8_t vneg1 = __riscv_vmv_v_x_i32m8((int32_t)-1, vl);
            __riscv_vse32_v_i32m8((int32_t *)row + j, vneg1, vl);
            j += (uint32_t)vl;
        }
    }
}
