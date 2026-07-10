/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3957
 * Dataset record id: teacher::codenet_9773d771e3ed4397_simple_seed::grounded_direct_v1
 * sample_id: codenet_9773d771e3ed4397_simple_seed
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
void simple_seed(char d, int l, int width, int *restrict map, int *restrict X, int *restrict Y) {
    if (d == 'W') {
        *X -= l;
    }
    if (d == 'S') {
        for (int i = 0; i <= l; ++i) {
            map[(*Y - i) * width + *X] = 1;
        }
        *Y -= l;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(char d, int l, int width, int *restrict map, int *restrict X, int *restrict Y)
{
    int x = *X;
    int y = *Y;

    if (d == 'W') {
        x -= l;
        *X = x;
    }

    if (d == 'S') {
        int len = l + 1;
        if (len > 0) {
            int *ptr = &map[y * width + x];
            ptrdiff_t stride_bytes = -(ptrdiff_t)width * (ptrdiff_t)sizeof(int);

            int remaining = len;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
                __riscv_vsse32_v_i32m1(ptr, stride_bytes, ones, vl);
                ptr = (int *)((char *)ptr + stride_bytes * (ptrdiff_t)vl);
                remaining -= (int)vl;
            }
        }

        y -= l;
        *Y = y;
    }
}
