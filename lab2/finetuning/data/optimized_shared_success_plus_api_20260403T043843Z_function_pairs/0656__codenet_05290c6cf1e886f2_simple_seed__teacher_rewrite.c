/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0656
 * Dataset record id: teacher::codenet_05290c6cf1e886f2_simple_seed::grounded_direct_v1
 * sample_id: codenet_05290c6cf1e886f2_simple_seed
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
void clear_from_positions(int h, const int *restrict py, int (*restrict f)[5]) {
    for (int x = 0; x < 5; ++x) {
        for (int y = py[x]; y < h; ++y) {
            f[y][x] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void clear_from_positions(int h, const int *restrict py, int (*restrict f)[5])
{
    if (h <= 0) {
        return;
    }

    const ptrdiff_t stride = (ptrdiff_t)(5 * (int)sizeof(int32_t));

    for (int x = 0; x < 5; ++x) {
        int y = py[x];
        if (y < 0) {
            y = 0;
        }
        if (y >= h) {
            continue;
        }

        int remaining = h - y;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)&f[y][x], stride, z, vl);
            y += (int)vl;
            remaining -= (int)vl;
        }
    }
}
