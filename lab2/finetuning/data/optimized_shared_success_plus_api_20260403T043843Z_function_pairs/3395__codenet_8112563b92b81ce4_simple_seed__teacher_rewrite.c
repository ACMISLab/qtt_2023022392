/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3395
 * Dataset record id: teacher::codenet_8112563b92b81ce4_simple_seed::grounded_direct_v1
 * sample_id: codenet_8112563b92b81ce4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int clear_cell_and_neighbors(int *c, int h, int w, int y, int x) {
    if ((unsigned)y >= (unsigned)h || (unsigned)x >= (unsigned)w) {
        return 0;
    }
    int center = y * w + x;
    if (c[center] == 0) {
        return 0;
    }
    c[center] = 0;
    int cleared = 1;
    for (int k = 0; k < 9; ++k) {
        int not_center = k != 4;
        int ny = y + k / 3 - 1;
        int nx = x + k % 3 - 1;
        int in_bounds = (unsigned)ny < (unsigned)h && (unsigned)nx < (unsigned)w;
        if (not_center && in_bounds) {
            int idx = ny * w + nx;
            int v = c[idx];
            c[idx] = 0;
            cleared += v != 0;
        }
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_cell_and_neighbors(int *c, int h, int w, int y, int x)
{
    if ((unsigned)y >= (unsigned)h || (unsigned)x >= (unsigned)w) {
        return 0;
    }

    int center = y * w + x;
    if (c[center] == 0) {
        return 0;
    }

    c[center] = 0;
    int cleared = 1;

    int start_x = x - 1;
    int end_x = x + 1;

    for (int ny = y - 1; ny <= y + 1; ++ny) {
        if ((unsigned)ny >= (unsigned)h) {
            continue;
        }

        int start = start_x;
        if (start < 0) start = 0;
        int end = end_x;
        if (end >= w) end = w - 1;

        int len = end - start + 1;
        if (len <= 0) {
            continue;
        }

        int *rowp = c + ny * w + start;

        size_t vl = __riscv_vsetvl_e32m1((size_t)len);
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)rowp, vl);
        vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        cleared += (int)__riscv_vcpop_m_b32(nz, vl);

        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)rowp, z, vl);
    }

    return cleared;
}
