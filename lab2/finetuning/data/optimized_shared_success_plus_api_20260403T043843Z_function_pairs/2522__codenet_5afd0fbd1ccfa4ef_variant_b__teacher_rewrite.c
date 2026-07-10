/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2522
 * Dataset record id: teacher::codenet_5afd0fbd1ccfa4ef_variant_b::grounded_direct_v1
 * sample_id: codenet_5afd0fbd1ccfa4ef_variant_b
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
int sieve_style_matrix_prefix(int rows, int cols, unsigned char grid[rows][cols], int rank[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int active_count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (grid[r][c]) {
                ++active_count;
                rank[r][c] = active_count;

                int row_step = r + 1;
                int col_step = c + 1;
                for (int rr = r + row_step; rr < rows; rr += row_step) {
                    for (int cc = c + col_step; cc < cols; cc += col_step) {
                        grid[rr][cc] = 0;
                    }
                }
            } else {
                rank[r][c] = active_count;
            }
        }
    }

    return active_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_style_matrix_prefix(int rows, int cols, unsigned char grid[rows][cols], int rank[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int active_count = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (grid[r][c]) {
                ++active_count;
                rank[r][c] = active_count;

                int row_step = r + 1;
                int col_step = c + 1;
                for (int rr = r + row_step; rr < rows; rr += row_step) {
                    if (col_step == 1) {
                        int start = c + 1;
                        int rem = cols - start;
                        uint8_t *p = (uint8_t *)&grid[rr][start];

                        while (rem > 0) {
                            size_t vl = __riscv_vsetvl_e8m8((size_t)rem);
                            vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
                            __riscv_vse8_v_u8m8(p, vz, vl);
                            p += vl;
                            rem -= (int)vl;
                        }
                    } else {
                        for (int cc = c + col_step; cc < cols; cc += col_step) {
                            grid[rr][cc] = 0;
                        }
                    }
                }
            } else {
                rank[r][c] = active_count;
            }
        }
    }

    return active_count;
}
