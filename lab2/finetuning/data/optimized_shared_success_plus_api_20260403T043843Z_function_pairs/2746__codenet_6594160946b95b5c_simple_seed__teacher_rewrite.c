/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2746
 * Dataset record id: teacher::codenet_6594160946b95b5c_simple_seed::grounded_direct_v1
 * sample_id: codenet_6594160946b95b5c_simple_seed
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
void carve_path_simple(int *restrict map, int cols, int *restrict x, int *restrict y, char dire, int dist) {
    int dx = (dire == 'E') - (dire == 'W');
    int dy = (dire == 'N') - (dire == 'S');
    int x0 = *x;
    int y0 = *y;

    if (dx != 0 || dy != 0) {
        for (int i = 0; i < dist; ++i) {
            int nx = x0 + dx * (i + 1);
            int ny = y0 + dy * (i + 1);
            map[nx * cols + ny] = 0;
        }
        *x = x0 + dx * dist;
        *y = y0 + dy * dist;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void carve_path_simple(int *restrict map, int cols, int *restrict x, int *restrict y, char dire, int dist)
{
    int dx = (dire == 'E') - (dire == 'W');
    int dy = (dire == 'N') - (dire == 'S');
    int x0 = *x;
    int y0 = *y;

    if (dx != 0 || dy != 0) {
        if (dist > 0) {
            int stride = dx * cols + dy;
            int idx = (x0 + dx) * cols + (y0 + dy);
            int32_t *p = (int32_t *)(map + idx);
            ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

            size_t vlmax = __riscv_vsetvlmax_e32m1();
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

            int remaining = dist;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                if (stride == 1) {
                    __riscv_vse32_v_i32m1(p, vzero, vl);
                    p += (ptrdiff_t)vl;
                } else {
                    __riscv_vsse32_v_i32m1(p, byte_stride, vzero, vl);
                    p += (ptrdiff_t)vl * (ptrdiff_t)stride;
                }
                remaining -= (int)vl;
            }
        }

        *x = x0 + dx * dist;
        *y = y0 + dy * dist;
    }
}
