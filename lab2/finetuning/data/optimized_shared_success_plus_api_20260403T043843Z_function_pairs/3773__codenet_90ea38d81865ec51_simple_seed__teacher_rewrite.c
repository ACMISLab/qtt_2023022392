/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3773
 * Dataset record id: teacher::codenet_90ea38d81865ec51_simple_seed::grounded_direct_v1
 * sample_id: codenet_90ea38d81865ec51_simple_seed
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
void move(char d, int l, int *nx, int ny, int cols, int *grid) {
    int step = (d == 'E') - (d == 'W');
    for (int i = 0; i < l; ++i) {
        *nx += step;
        *(grid + (*nx) * cols + ny) += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move(char d, int l, int *nx, int ny, int cols, int *grid)
{
    int step = (d == 'E') - (d == 'W');
    if (l <= 0) return;

    int x0 = *nx;

    if (step == 0) {
        int idx = x0 * cols + ny;
        grid[idx] += l;
        return;
    }

    if (cols == 1) {
        int start = (step > 0) ? (x0 + 1 + ny) : (x0 - l + ny);
        int i = 0;
        while (i < l) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
            const int32_t *p = (const int32_t *)(grid + start + i);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            v = __riscv_vadd_vx_i32m1(v, 1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(grid + start + i), v, vl);
            i += (int)vl;
        }
        *nx = x0 + step * l;
        return;
    }

    if (cols == 0) {
        grid[ny] += l;
        *nx = x0 + step * l;
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int) * (ptrdiff_t)step;
    int *p = grid + (x0 + step) * cols + ny;
    int i = 0;
    while (i < l) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(l - i));
        vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)p, stride, vl);
        v = __riscv_vadd_vx_i32m1(v, 1, vl);
        __riscv_vsse32_v_i32m1((int32_t *)p, stride, v, vl);
        p += (ptrdiff_t)vl * (ptrdiff_t)cols * (ptrdiff_t)step;
        i += (int)vl;
    }
    *nx = x0 + step * l;
}
