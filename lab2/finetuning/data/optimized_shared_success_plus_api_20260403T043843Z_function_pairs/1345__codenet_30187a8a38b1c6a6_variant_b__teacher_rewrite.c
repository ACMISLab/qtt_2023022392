/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1345
 * Dataset record id: teacher::codenet_30187a8a38b1c6a6_variant_b::grounded_direct_v1
 * sample_id: codenet_30187a8a38b1c6a6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int find_value_or_neighborhood_hit(const int *grid, int rows, int cols, int key) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (key == 10) {
        return 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            if (grid[idx] == key) {
                return 1;
            }

            if (r > 0 && r + 1 < rows && c > 0 && c + 1 < cols) {
                int neighbor_sum =
                    grid[(r - 1) * cols + c] +
                    grid[(r + 1) * cols + c] +
                    grid[r * cols + (c - 1)] +
                    grid[r * cols + (c + 1)];
                if (neighbor_sum == key) {
                    return 1;
                }
            }
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_value_or_neighborhood_hit(const int *grid, int rows, int cols, int key)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    if (key == 10) {
        return 1;
    }

    const int32_t *g = (const int32_t *)grid;

    for (int r = 0; r < rows; ++r) {
        const int32_t *row = g + (ptrdiff_t)r * (ptrdiff_t)cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(row + c, vl);
            vbool32_t m = __riscv_vmseq_vx_i32m1_b32(v, (int32_t)key, vl);
            if (__riscv_vfirst_m_b32(m, vl) >= 0) {
                return 1;
            }
            c += (int)vl;
        }
    }

    if (rows > 2 && cols > 2) {
        for (int r = 1; r + 1 < rows; ++r) {
            const int32_t *row_above = g + (ptrdiff_t)(r - 1) * (ptrdiff_t)cols;
            const int32_t *row_mid   = g + (ptrdiff_t)r * (ptrdiff_t)cols;
            const int32_t *row_below = g + (ptrdiff_t)(r + 1) * (ptrdiff_t)cols;

            int c = 1;
            while (c + 1 < cols) {
                size_t avl = (size_t)((cols - 1) - c);
                size_t vl = __riscv_vsetvl_e32m1(avl);

                vint32m1_t v_up    = __riscv_vle32_v_i32m1(row_above + c, vl);
                vint32m1_t v_down  = __riscv_vle32_v_i32m1(row_below + c, vl);
                vint32m1_t v_left  = __riscv_vle32_v_i32m1(row_mid + (c - 1), vl);
                vint32m1_t v_right = __riscv_vle32_v_i32m1(row_mid + (c + 1), vl);

                vint32m1_t s1 = __riscv_vadd_vv_i32m1(v_up, v_down, vl);
                vint32m1_t s2 = __riscv_vadd_vv_i32m1(v_left, v_right, vl);
                vint32m1_t sum = __riscv_vadd_vv_i32m1(s1, s2, vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(sum, (int32_t)key, vl);
                if (__riscv_vfirst_m_b32(m, vl) >= 0) {
                    return 1;
                }

                c += (int)vl;
            }
        }
    }

    return 0;
}
