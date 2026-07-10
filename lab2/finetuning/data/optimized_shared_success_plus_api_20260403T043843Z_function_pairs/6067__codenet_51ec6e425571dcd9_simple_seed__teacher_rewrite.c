/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6067
 * Dataset record id: teacher::codenet_51ec6e425571dcd9_simple_seed::whitelist_strict_v1
 * sample_id: codenet_51ec6e425571dcd9_simple_seed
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
void tume(int h, int w, int *restrict board) {
    for (int pass = 0; pass < h; ++pass) {
        for (int i = h - 1; i >= 1; --i) {
            int row = i * w;
            int prev_row = row - w;
            for (int j = 0; j < w; ++j) {
                int idx = row + j;
                int up = prev_row + j;
                int cur = board[idx];
                int above = board[up];
                int move = (cur == 0);
                board[idx] = move ? above : cur;
                board[up] = move ? cur : above;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void tume(int h, int w, int *restrict board)
{
    if (h <= 1 || w <= 0) {
        return;
    }

    int32_t *b = (int32_t *)board;
    const size_t stride = (size_t)w;

    for (int pass = 0; pass < h; ++pass) {
        for (int i = h - 1; i >= 1; --i) {
            int32_t *rowp = b + ((size_t)i * stride);
            int32_t *abovep = rowp - stride;
            size_t remaining = stride;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m4(remaining);
                vint32m4_t vcur = __riscv_vle32_v_i32m4(rowp, vl);
                vbool8_t m = __riscv_vmseq_vx_i32m4_b8(vcur, 0, vl);
                vint32m4_t vabove = __riscv_vle32_v_i32m4(abovep, vl);

                __riscv_vse32_v_i32m4_m(m, rowp, vabove, vl);
                __riscv_vse32_v_i32m4_m(m, abovep, vcur, vl);

                rowp += vl;
                abovep += vl;
                remaining -= vl;
            }
        }
    }
}
