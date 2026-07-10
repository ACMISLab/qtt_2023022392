/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1146
 * Dataset record id: teacher::codenet_28aeddafdf0bde5e_simple_seed::grounded_direct_v1
 * sample_id: codenet_28aeddafdf0bde5e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void carve_path(int *field, int cols, int *x, int *y, char c, int d) {
    int dx = 0;
    int dy = 0;
    if (c == 'W') dx = -1;
    if (c == 'E') dx = 1;
    if (c == 'S') dy = -1;
    if (c == 'N') dy = 1;
    int x0 = *x;
    int y0 = *y;
    for (int j = 0; j < d; ++j) {
        int nx = x0 + (j + 1) * dx;
        int ny = y0 + (j + 1) * dy;
        field[ny * cols + nx] = 0;
    }
    *x = x0 + d * dx;
    *y = y0 + d * dy;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void carve_path(int *field, int cols, int *x, int *y, char c, int d)
{
    int dx = 0;
    int dy = 0;
    if (c == 'W') dx = -1;
    if (c == 'E') dx = 1;
    if (c == 'S') dy = -1;
    if (c == 'N') dy = 1;
    int x0 = *x;
    int y0 = *y;

    if (d > 0) {
        const ptrdiff_t step_elems = (ptrdiff_t)dx + (ptrdiff_t)dy * (ptrdiff_t)cols;
        const ptrdiff_t base_elems = (ptrdiff_t)(y0 + dy) * (ptrdiff_t)cols + (ptrdiff_t)(x0 + dx);
        const ptrdiff_t stride_bytes = step_elems * (ptrdiff_t)sizeof(int);

        int j = 0;
        while (j < d) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(d - j));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            int *base = field + base_elems + (ptrdiff_t)j * step_elems;
            __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);
            j += (int)vl;
        }
    }

    *x = x0 + d * dx;
    *y = y0 + d * dy;
}
