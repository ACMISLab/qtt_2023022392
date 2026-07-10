/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0776
 * Dataset record id: teacher::codenet_0f93fc3c1b38bb2a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f93fc3c1b38bb2a_simple_seed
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
_Bool move_cell_up_through_zeros(int *restrict g, int width, int x, int y) {
    _Bool fg = 0;
    int tmp = g[y * width + x];
    g[y * width + x] = 0;
    while (y > 0 && g[(y - 1) * width + x] == 0) {
        --y;
        fg = 1;
    }
    g[y * width + x] = tmp;
    return fg;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
_Bool move_cell_up_through_zeros(int *restrict g, int width, int x, int y)
{
    _Bool fg = 0;
    int tmp = g[y * width + x];
    g[y * width + x] = 0;

    const ptrdiff_t stride = -(ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);
    const int32_t *col = (const int32_t *)g + x;

    while (y > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)y);

        const int32_t *base = col + (ptrdiff_t)(y - 1) * (ptrdiff_t)width;

        vint32m1_t v = __riscv_vlse32_v_i32m1(base, stride, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        long idx = __riscv_vfirst_m_b32(m, vl);

        if (idx < 0) {
            y -= (int)vl;
            fg = 1;
            continue;
        }

        if (idx != 0) {
            y -= (int)idx;
            fg = 1;
        }
        break;
    }

    g[y * width + x] = tmp;
    return fg;
}
