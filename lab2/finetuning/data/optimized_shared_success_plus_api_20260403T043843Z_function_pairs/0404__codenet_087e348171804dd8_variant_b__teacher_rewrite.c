/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0404
 * Dataset record id: teacher::codenet_087e348171804dd8_variant_b::grounded_direct_v1
 * sample_id: codenet_087e348171804dd8_variant_b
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
int sieve_like_neighbor_pivots(const int *grid, unsigned char *alive, int rows, int cols) {
    if (!grid || !alive || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            alive[idx] = (unsigned char)(grid[idx] != 0);
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int ret = 0;
    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int idx = i * cols + j;
            if (!alive[idx]) {
                continue;
            }

            int neighbor_sum =
                grid[(i - 1) * cols + j] +
                grid[(i + 1) * cols + j] +
                grid[i * cols + (j - 1)] +
                grid[i * cols + (j + 1)];

            if (grid[idx] * 4 >= neighbor_sum) {
                ret++;

                for (int r = i + i; r < rows - 1; r += i) {
                    alive[r * cols + j] = 0;
                }
                for (int c = j + j; c < cols - 1; c += j) {
                    alive[i * cols + c] = 0;
                }
            }
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_like_neighbor_pivots(const int *grid, unsigned char *alive, int rows, int cols)
{
    if (!grid || !alive || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_off = r * cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(grid + row_off + c, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            vuint8mf4_t ones = __riscv_vmv_v_x_u8mf4(1, vl);
            vuint8mf4_t zeros = __riscv_vmv_v_x_u8mf4(0, vl);
            vuint8mf4_t out = __riscv_vmerge_vvm_u8mf4(zeros, ones, nz, vl);
            __riscv_vse8_v_u8mf4(alive + row_off + c, out, vl);
            c += (int)vl;
        }
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int ret = 0;
    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int idx = i * cols + j;
            if (!alive[idx]) {
                continue;
            }

            int neighbor_sum =
                grid[(i - 1) * cols + j] +
                grid[(i + 1) * cols + j] +
                grid[i * cols + (j - 1)] +
                grid[i * cols + (j + 1)];

            if (grid[idx] * 4 >= neighbor_sum) {
                ret++;

                for (int r = i + i; r < rows - 1; r += i) {
                    alive[r * cols + j] = 0;
                }
                for (int c2 = j + j; c2 < cols - 1; c2 += j) {
                    alive[i * cols + c2] = 0;
                }
            }
        }
    }

    return ret;
}
