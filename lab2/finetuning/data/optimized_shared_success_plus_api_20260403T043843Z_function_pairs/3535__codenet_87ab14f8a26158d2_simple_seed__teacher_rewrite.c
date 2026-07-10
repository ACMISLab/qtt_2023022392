/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3535
 * Dataset record id: teacher::codenet_87ab14f8a26158d2_simple_seed::grounded_direct_v1
 * sample_id: codenet_87ab14f8a26158d2_simple_seed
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
void draw_segment_simple(int *restrict a, int width, int *restrict x, int *restrict y, int i, char d) {
    int dx = 0;
    int dy = 0;

    if (d == 'N') {
        dy = -1;
    } else if (d == 'E') {
        dx = 1;
    } else if (d == 'W') {
        dx = -1;
    } else {
        return;
    }

    for (int j = 1; j <= i; ++j) {
        a[(*y + dy * j) * width + (*x + dx * j)] = 2;
    }

    *x += dx * i;
    *y += dy * i;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void draw_segment_simple(int *restrict a, int width, int *restrict x, int *restrict y, int i, char d)
{
    int dx = 0;
    int dy = 0;

    if (d == 'N') {
        dy = -1;
    } else if (d == 'E') {
        dx = 1;
    } else if (d == 'W') {
        dx = -1;
    } else {
        return;
    }

    if (i > 0) {
        int base = (*y) * width + (*x);
        if (dy != 0) {
            int32_t *pa = (int32_t *)a;
            ptrdiff_t stride = (ptrdiff_t)dy * (ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);
            int32_t *p = pa + base + dy * width;

            int remaining = i;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v2 = __riscv_vmv_v_x_i32m1(2, vl);
                __riscv_vsse32_v_i32m1(p, stride, v2, vl);
                p = (int32_t *)((char *)p + stride * (ptrdiff_t)vl);
                remaining -= (int)vl;
            }
        } else {
            int32_t *pa = (int32_t *)a;
            int start = (dx > 0) ? (base + 1) : (base - i);

            int remaining = i;
            int off = 0;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v2 = __riscv_vmv_v_x_i32m1(2, vl);
                __riscv_vse32_v_i32m1(pa + start + off, v2, vl);
                off += (int)vl;
                remaining -= (int)vl;
            }
        }
    }

    *x += dx * i;
    *y += dy * i;
}
