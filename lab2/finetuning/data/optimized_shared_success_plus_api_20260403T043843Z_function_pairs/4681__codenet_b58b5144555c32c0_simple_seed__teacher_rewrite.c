/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4681
 * Dataset record id: teacher::codenet_b58b5144555c32c0_simple_seed::grounded_direct_v1
 * sample_id: codenet_b58b5144555c32c0_simple_seed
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
void erase_vertical_path(int current_x, int *restrict current_y, char dir, int dist, unsigned char *restrict gems, int width) {
    int step = (dir == 'N') ? 1 : -1;
    int y0 = *current_y;
    for (int i = 0; i < dist; ++i) {
        int y = y0 + (i + 1) * step;
        gems[y * width + current_x] = 0;
    }
    *current_y = y0 + dist * step;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void erase_vertical_path(int current_x, int *restrict current_y, char dir, int dist, unsigned char *restrict gems, int width)
{
    int step = (dir == 'N') ? 1 : -1;
    int y0 = *current_y;

    if (dist > 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)width;
        unsigned char *base =
            gems + (ptrdiff_t)(y0 + step) * (ptrdiff_t)width + (ptrdiff_t)current_x;

        for (int i = 0; i < dist;) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(dist - i));
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(base + (ptrdiff_t)i * byte_stride, byte_stride, vzero, vl);
            i += (int)vl;
        }
    }

    *current_y = y0 + dist * step;
}
