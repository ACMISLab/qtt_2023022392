/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4995
 * Dataset record id: teacher::codenet_c3c47099e017fb7e_simple_seed::grounded_direct_v1
 * sample_id: codenet_c3c47099e017fb7e_simple_seed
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
void carve_path(int *restrict map, int width, int *restrict x, int *restrict y, int dist, char dire) {
    int dx = (dire == 'E') - (dire == 'W');
    int dy = (dire == 'N') - (dire == 'S');
    int x0 = *x;
    int y0 = *y;
    int steps = ((dx != 0) || (dy != 0)) ? dist : 0;

    for (int i = 0; i < steps; ++i) {
        int step = i + 1;
        int xi = x0 + dx * step;
        int yi = y0 + dy * step;
        map[xi * width + yi] = 0;
    }

    *x = x0 + dx * steps;
    *y = y0 + dy * steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void carve_path(int *restrict map, int width, int *restrict x, int *restrict y, int dist, char dire)
{
    int dx = (dire == 'E') - (dire == 'W');
    int dy = (dire == 'N') - (dire == 'S');
    int x0 = *x;
    int y0 = *y;
    int steps = ((dx != 0) || (dy != 0)) ? dist : 0;

    if (steps > 0) {
        const int stride_elems = (dx != 0) ? (dx * width) : dy;
        const ptrdiff_t byte_stride = (ptrdiff_t)stride_elems * (ptrdiff_t)sizeof(int32_t);

        int xi1 = x0 + dx;
        int yi1 = y0 + dy;
        int base_index = xi1 * width + yi1;
        int32_t *base = (int32_t *)(map + base_index);

        int remaining = steps;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(base, byte_stride, vzero, vl);
            base += (ptrdiff_t)stride_elems * (ptrdiff_t)vl;
            remaining -= (int)vl;
        }
    }

    *x = x0 + dx * steps;
    *y = y0 + dy * steps;
}
