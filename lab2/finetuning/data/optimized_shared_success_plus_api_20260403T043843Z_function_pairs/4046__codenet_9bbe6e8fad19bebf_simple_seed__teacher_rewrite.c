/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4046
 * Dataset record id: teacher::codenet_9bbe6e8fad19bebf_simple_seed::grounded_direct_v1
 * sample_id: codenet_9bbe6e8fad19bebf_simple_seed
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
void update_cell_path_simple(int *restrict cell, int width, int *restrict pos_x, int *restrict pos_y, const char *restrict S, int x) {
    int px = *pos_x;
    int py = *pos_y;

    if (S[0] == 'S') {
        for (int i = 1; i <= x; ++i) {
            cell[px * width + (py - i)] = 0;
        }
        py -= x;
    } else if (S[0] == 'W') {
        for (int i = 1; i <= x; ++i) {
            cell[(px - i) * width + py] = 0;
        }
        px -= x;
    }

    *pos_x = px;
    *pos_y = py;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void update_cell_path_simple(int *restrict cell, int width, int *restrict pos_x, int *restrict pos_y, const char *restrict S, int x)
{
    int px = *pos_x;
    int py = *pos_y;

    char dir = S[0];
    if (dir == 'S') {
        if (x > 0) {
            int n = x;
            int base = px * width + (py - n);
            int i = 0;
            int32_t *p = (int32_t *)(cell + base);
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(p + i, vz, vl);
                i += (int)vl;
            }
        }
        py -= x;
    } else if (dir == 'W') {
        if (x > 0) {
            int n = x;
            ptrdiff_t stride_bytes = (ptrdiff_t)width * (ptrdiff_t)sizeof(int32_t);
            int base = (px - n) * width + py;
            int i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(cell + base + i * width), stride_bytes, vz, vl);
                i += (int)vl;
            }
        }
        px -= x;
    }

    *pos_x = px;
    *pos_y = py;
}
