/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1145
 * Dataset record id: teacher::codenet_28a41bcad26f8c3c_simple_seed::grounded_direct_v1
 * sample_id: codenet_28a41bcad26f8c3c_simple_seed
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
void refill_board_column(int *restrict board, int height, int width, int w,
                         const int *restrict que, int que_len) {
    for (int h = 0; h < height; ++h) {
        board[h * width + w] = 0;
    }

    int max_fill = height - 1;
    if (max_fill < 0) {
        max_fill = 0;
    }
    int fill = que_len < max_fill ? que_len : max_fill;

    for (int k = 0; k < fill; ++k) {
        int h = height - 1 - k;
        board[h * width + w] = que[k];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void refill_board_column(int *restrict board, int height, int width, int w, const int *restrict que, int que_len)
{
    if (width == 0) {
        for (int h = 0; h < height; ++h) {
            board[h * width + w] = 0;
        }

        int max_fill = height - 1;
        if (max_fill < 0) {
            max_fill = 0;
        }
        int fill = que_len < max_fill ? que_len : max_fill;

        for (int k = 0; k < fill; ++k) {
            int h = height - 1 - k;
            board[h * width + w] = que[k];
        }
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)width * (ptrdiff_t)sizeof(int);

    int h = 0;
    while (h < height) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(height - h));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        int *base = board + (ptrdiff_t)h * (ptrdiff_t)width + w;
        __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);
        h += (int)vl;
    }

    int max_fill = height - 1;
    if (max_fill < 0) {
        max_fill = 0;
    }
    int fill = que_len < max_fill ? que_len : max_fill;

    const ptrdiff_t neg_stride_bytes = -(ptrdiff_t)width * (ptrdiff_t)sizeof(int);

    int k = 0;
    while (k < fill) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(fill - k));
        vint32m1_t vq = __riscv_vle32_v_i32m1(que + k, vl);
        int row = height - 1 - k;
        int *base = board + (ptrdiff_t)row * (ptrdiff_t)width + w;
        __riscv_vsse32_v_i32m1(base, neg_stride_bytes, vq, vl);
        k += (int)vl;
    }
}
