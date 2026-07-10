/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1334
 * Dataset record id: teacher::codenet_2fa8699b7ca00468_simple_seed::grounded_direct_v1
 * sample_id: codenet_2fa8699b7ca00468_simple_seed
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
void search(int a[][21], char d, int i, int *restrict x, int *restrict y) {
    int dy = 0;
    if (d == 'N') {
        dy = 1;
    } else if (d == 'S') {
        dy = -1;
    }

    if (dy != 0) {
        for (int j = 1; j <= i; ++j) {
            a[*y + j *dy][*x] = 2;
        }
        *y += i * dy;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void search(int a[][21], char d, int i, int *restrict x, int *restrict y)
{
    int dy;
    if (d == 'N') {
        dy = 1;
    } else if (d == 'S') {
        dy = -1;
    } else {
        return;
    }

    int xi = *x;
    int yi = *y;

    if (i > 0) {
        int32_t *base = (int32_t *)&a[yi + dy][xi];
        ptrdiff_t stride = (ptrdiff_t)(dy * 21 * (int)sizeof(int32_t));
        int remaining = i;
        int32_t *p = base;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vmv_v_x_i32m1(2, vl);
            __riscv_vsse32_v_i32m1(p, stride, v, vl);
            p = (int32_t *)((char *)p + (ptrdiff_t)vl * stride);
            remaining -= (int)vl;
        }
    }

    *y = yi + i * dy;
}
