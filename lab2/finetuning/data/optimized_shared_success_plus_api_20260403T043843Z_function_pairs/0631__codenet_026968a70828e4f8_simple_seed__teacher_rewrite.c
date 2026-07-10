/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0631
 * Dataset record id: teacher::codenet_026968a70828e4f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_026968a70828e4f8_simple_seed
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
int clear_adjacent_cells(int *map, int rows, int cols, int y, int x) {
    int cleared = 0;
    for (int k = 0; k < 9; ++k) {
        int dy = k / 3 - 1;
        int dx = k % 3 - 1;
        int ny = y + dy;
        int nx = x + dx;
        if ((dy != 0 || dx != 0) && ny >= 0 && ny < rows && nx >= 0 && nx < cols) {
            int idx = ny * cols + nx;
            if (map[idx] != 0) {
                map[idx] = 0;
                ++cleared;
            }
        }
    }
    return cleared;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int clear_adjacent_cells(int *map, int rows, int cols, int y, int x)
{
    int cleared = 0;

    if (rows <= 0 || cols <= 0) return 0;

    if (y - 1 >= 0 && y - 1 < rows) {
        int ny = y - 1;
        int nx0 = x - 1;
        int nx1 = x + 1;
        if (nx0 < 0) nx0 = 0;
        if (nx1 >= cols) nx1 = cols - 1;

        if (nx0 <= nx1) {
            int n = nx1 - nx0 + 1;
            int32_t *row = (int32_t *)map + ny * cols + nx0;
            int remaining = n;
            int offset = 0;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1(row + offset, vl);
                vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                cleared += (int)__riscv_vcpop_m_b32(nz, vl);
                __riscv_vse32_v_i32m1(row + offset, __riscv_vmv_v_x_i32m1(0, vl), vl);
                remaining -= (int)vl;
                offset += (int)vl;
            }
        }
    }

    if (y >= 0 && y < rows) {
        int base = y * cols;

        int nx = x - 1;
        if (nx >= 0 && nx < cols) {
            int idx = base + nx;
            if (map[idx] != 0) {
                map[idx] = 0;
                ++cleared;
            }
        }

        nx = x + 1;
        if (nx >= 0 && nx < cols) {
            int idx = base + nx;
            if (map[idx] != 0) {
                map[idx] = 0;
                ++cleared;
            }
        }
    }

    if (y + 1 >= 0 && y + 1 < rows) {
        int ny = y + 1;
        int nx0 = x - 1;
        int nx1 = x + 1;
        if (nx0 < 0) nx0 = 0;
        if (nx1 >= cols) nx1 = cols - 1;

        if (nx0 <= nx1) {
            int n = nx1 - nx0 + 1;
            int32_t *row = (int32_t *)map + ny * cols + nx0;
            int remaining = n;
            int offset = 0;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t v = __riscv_vle32_v_i32m1(row + offset, vl);
                vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
                cleared += (int)__riscv_vcpop_m_b32(nz, vl);
                __riscv_vse32_v_i32m1(row + offset, __riscv_vmv_v_x_i32m1(0, vl), vl);
                remaining -= (int)vl;
                offset += (int)vl;
            }
        }
    }

    return cleared;
}
