/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6830
 * Dataset record id: teacher::codenet_60685d21752a9019_simple_seed::grounded_direct_v1
 * sample_id: codenet_60685d21752a9019_simple_seed
 * split: val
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
void update_feeld_simple(char c, int d, int cols, int feeld[restrict static 1][cols], int *restrict x, int *restrict y) {
    if (c == 'E') {
        int x0 = *x;
        int row = *y;
        for (int j = 0; j < d; ++j) {
            feeld[row][x0 + j + 1] = 0;
        }
        *x = x0 + d;
    }
    if (c == 'S') {
        int y0 = *y;
        int col = *x;
        for (int j = 0; j < d; ++j) {
            feeld[y0 + j + 1][col] = 0;
        }
        *y = y0 + d;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_feeld_simple(char c, int d, int cols, int feeld[restrict static 1][cols], int *restrict x, int *restrict y)
{
    if (c == 'E') {
        int x0 = *x;
        int row = *y;

        int remaining = d;
        int *p = &feeld[row][x0 + 1];
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)p, vz, vl);
            p += (int)vl;
            remaining -= (int)vl;
        }

        *x = x0 + d;
    }

    if (c == 'S') {
        int y0 = *y;
        int col = *x;

        int remaining = d;
        int *p = &feeld[y0 + 1][col];
        ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)p, stride_bytes, vz, vl);
            p += (int)vl * cols;
            remaining -= (int)vl;
        }

        *y = y0 + d;
    }
}
