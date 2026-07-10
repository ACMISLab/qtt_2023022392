/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1354
 * Dataset record id: teacher::codenet_30a2a3ef10ec9d2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_30a2a3ef10ec9d2a_simple_seed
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
void collapse_stones_column(int h, int w, int j, int c, int empty, int stones[restrict h][w]) {
    while (c + 1 < h) {
        stones[c][j] = stones[c + 1][j];
        ++c;
    }
    while (c < h) {
        stones[c][j] = empty;
        ++c;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_stones_column(int h, int w, int j, int c, int empty, int stones[restrict h][w])
{
    if (c >= h) {
        return;
    }

    if (c + 1 < h) {
        ptrdiff_t stride = (ptrdiff_t)w * (ptrdiff_t)sizeof(int32_t);
        int32_t *dst = (int32_t *)&stones[c][j];
        const int32_t *src = (const int32_t *)&stones[c + 1][j];
        size_t remaining = (size_t)(h - c - 1);

        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride, vl);
            __riscv_vsse32_v_i32m1(dst, stride, v, vl);
            remaining -= vl;
            src = (const int32_t *)((const char *)src + (ptrdiff_t)vl * stride);
            dst = (int32_t *)((char *)dst + (ptrdiff_t)vl * stride);
        }
    }

    stones[h - 1][j] = empty;
}
