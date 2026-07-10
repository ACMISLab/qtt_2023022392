/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4000
 * Dataset record id: teacher::codenet_9a143f04594a07db_simple_seed::grounded_direct_v1
 * sample_id: codenet_9a143f04594a07db_simple_seed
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
void drop(int row, int col, int cols, int *restrict b) {
    for (int i = row; i > 0; --i) {
        b[i * cols + col] = b[(i - 1) * cols + col];
    }
    b[col] = -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void drop(int row, int col, int cols, int *restrict b)
{
    if (row <= 0) {
        b[col] = -1;
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    int i = row;
    while (i > 0) {
        size_t remaining = (size_t)i;
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        int src_row = i - (int)vl;
        const int32_t *src = (const int32_t *)(b + src_row * cols + col);
        int32_t *dst = (int32_t *)(b + (src_row + 1) * cols + col);

        vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride, vl);
        __riscv_vsse32_v_i32m1(dst, stride, v, vl);

        i -= (int)vl;
    }

    b[col] = -1;
}
