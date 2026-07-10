/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0954
 * Dataset record id: teacher::codenet_1e19f34fa3da45d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_1e19f34fa3da45d7_simple_seed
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
int fill(int x, int y, int width, int height, unsigned char *restrict is_land) {
    if ((unsigned)x >= (unsigned)height || (unsigned)y >= (unsigned)width) {
        return 0;
    }

    int center = x * width + y;
    if (!is_land[center]) {
        return 0;
    }

    is_land[center] = 0;
    for (int d = 0; d < 9; ++d) {
        int dx = d / 3 - 1;
        int dy = d % 3 - 1;
        int nx = x + dx;
        int ny = y + dy;
        int valid = ((unsigned)nx < (unsigned)height) & ((unsigned)ny < (unsigned)width);
        int idx = valid ? (nx * width + ny) : center;
        unsigned char prev = is_land[idx];
        is_land[idx] = valid ? 0u : prev;
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill(int x, int y, int width, int height, unsigned char *restrict is_land)
{
    if ((unsigned)x >= (unsigned)height || (unsigned)y >= (unsigned)width) {
        return 0;
    }

    int center = x * width + y;
    if (!is_land[center]) {
        return 0;
    }

    is_land[center] = 0;

    int x0 = x - 1;
    int x1 = x + 1;
    int y0 = y - 1;
    int y1 = y + 1;

    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= height) x1 = height - 1;
    if (y1 >= width) y1 = width - 1;

    const int len = (y1 - y0) + 1;
    const size_t vl = __riscv_vsetvl_e8m1((size_t)len);
    const vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);

    for (int r = x0; r <= x1; ++r) {
        unsigned char *row = is_land + r * width + y0;
        __riscv_vse8_v_u8m1((uint8_t *)row, z, vl);
    }

    return 1;
}
