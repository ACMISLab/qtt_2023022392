/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1320
 * Dataset record id: teacher::codenet_2f15b7dde57bbabe_variant_b::grounded_direct_v1
 * sample_id: codenet_2f15b7dde57bbabe_variant_b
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
int build_symbol_cooccurrence(const unsigned char *grid, int rows, int cols,
                              unsigned int freq[256],
                              unsigned int cooc[256][256]) {
    int i = 0;
    while (i < 256) {
        int j = 0;
        freq[i] = 0;
        while (j < 256) {
            cooc[i][j] = 0;
            ++j;
        }
        ++i;
    }

    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int processed = 0;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            unsigned char center = grid[idx];
            ++freq[center];
            ++processed;

            if (c + 1 < cols) {
                unsigned char right = grid[idx + 1];
                ++cooc[center][right];
            }
            if (r + 1 < rows) {
                unsigned char down = grid[idx + cols];
                ++cooc[center][down];
            }
            if (r + 1 < rows && c + 1 < cols) {
                unsigned char down_right = grid[idx + cols + 1];
                ++cooc[center][down_right];
            }
            if (r + 1 < rows && c > 0) {
                unsigned char down_left = grid[idx + cols - 1];
                ++cooc[center][down_left];
            }

            ++c;
        }
        ++r;
    }

    return processed;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_symbol_cooccurrence(const unsigned char *grid, int rows, int cols,
                              unsigned int freq[256],
                              unsigned int cooc[256][256])
{
    {
        int32_t *pf = (int32_t *)freq;
        size_t n = 256u;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(pf, z, vl);
            pf += vl;
            n -= vl;
        }
    }
    {
        int32_t *pc = (int32_t *)&cooc[0][0];
        size_t n = 256u * 256u;
        while (n) {
            size_t vl = __riscv_vsetvl_e32m1(n);
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(pc, z, vl);
            pc += vl;
            n -= vl;
        }
    }

    if (grid == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int processed = 0;
    for (int r = 0; r < rows; ++r) {
        int row_base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = row_base + c;
            unsigned char center = grid[idx];
            ++freq[center];
            ++processed;

            if (c + 1 < cols) {
                unsigned char right = grid[idx + 1];
                ++cooc[center][right];
            }
            if (r + 1 < rows) {
                unsigned char down = grid[idx + cols];
                ++cooc[center][down];
            }
            if (r + 1 < rows && c + 1 < cols) {
                unsigned char down_right = grid[idx + cols + 1];
                ++cooc[center][down_right];
            }
            if (r + 1 < rows && c > 0) {
                unsigned char down_left = grid[idx + cols - 1];
                ++cooc[center][down_left];
            }
        }
    }

    return processed;
}
