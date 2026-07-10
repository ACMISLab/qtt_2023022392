/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3267
 * Dataset record id: teacher::codenet_7bab196cefba3ade_simple_seed::grounded_direct_v1
 * sample_id: codenet_7bab196cefba3ade_simple_seed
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
void drop(int iy, int x, int cols, int *restrict s) {
    for (int y = iy; y > 0; --y) {
        s[y * cols + x] = s[(y - 1) * cols + x];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void drop(int iy, int x, int cols, int *restrict s)
{
    int y = iy;
    while (y > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)y);
        int y0 = y - (int)vl + 1;

        ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
        const int32_t *src = (const int32_t *)s + (ptrdiff_t)(y0 - 1) * cols + x;
        int32_t *dst = (int32_t *)s + (ptrdiff_t)y0 * cols + x;

        vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride_bytes, vl);
        __riscv_vsse32_v_i32m1(dst, stride_bytes, v, vl);
        y -= (int)vl;
    }
}
