/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3789
 * Dataset record id: teacher::codenet_919f8466dd59302b_simple_seed::grounded_direct_v1
 * sample_id: codenet_919f8466dd59302b_simple_seed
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
void mark_path_step(int *restrict a, int width, int *restrict x, int *restrict y, int i, char d) {
    int dx = (d == 'E') - (d == 'W');
    int dy = (d == 'N') - (d == 'S');
    int valid = (d == 'N') || (d == 'S') || (d == 'E') || (d == 'W');
    int step = valid ? i : 0;
    int x0 = *x;
    int y0 = *y;

    for (int j = 1; j <= step; ++j) {
        int xx = x0 + dx * j;
        int yy = y0 + dy * j;
        a[yy * width + xx] = 2;
    }

    *x = x0 + dx * step;
    *y = y0 + dy * step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_path_step(int *restrict a, int width, int *restrict x, int *restrict y, int i, char d)
{
    int dx = (d == 'E') - (d == 'W');
    int dy = (d == 'N') - (d == 'S');
    int valid = (d == 'N') || (d == 'S') || (d == 'E') || (d == 'W');
    int step = valid ? i : 0;
    int x0 = *x;
    int y0 = *y;

    if (step > 0) {
        int stride_elems = dy * width + dx;
        if (stride_elems == 0) {
            a[y0 * width + x0] = 2;
        } else if (stride_elems == 1) {
            int *p = a + (y0 * width + x0) + 1;
            int remaining = step;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v2 = __riscv_vmv_v_x_i32m1(2, vl);
                __riscv_vse32_v_i32m1(p, v2, vl);
                p += (ptrdiff_t)vl;
                remaining -= (int)vl;
            }
        } else {
            ptrdiff_t byte_stride = (ptrdiff_t)stride_elems * (ptrdiff_t)sizeof(int);
            int *p = a + (y0 * width + x0) + stride_elems;
            int remaining = step;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v2 = __riscv_vmv_v_x_i32m1(2, vl);
                __riscv_vsse32_v_i32m1(p, byte_stride, v2, vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)stride_elems;
                remaining -= (int)vl;
            }
        }
    }

    *x = x0 + dx * step;
    *y = y0 + dy * step;
}
