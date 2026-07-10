/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6740
 * Dataset record id: teacher::codenet_37bd87aace0e2173_variant_b::grounded_direct_v1
 * sample_id: codenet_37bd87aace0e2173_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int longest_mirror_block_rows(const int *grid, int rows, int cols, int layer, int *memo) {
    if (grid == 0 || rows <= 0 || cols <= 0 || layer < 0 || layer > rows) {
        return 0;
    }

    {
        int remaining_rows = rows - 2 * layer;
        if (remaining_rows <= 0) {
            return 0;
        }
        if (remaining_rows == 1) {
            return 1;
        }

        if (memo != 0 && memo[layer] >= 0) {
            return memo[layer];
        }

        int best = 1;
        for (int block_h = 1; block_h <= remaining_rows / 2; ++block_h) {
            int equal = 1;
            for (int r = 0; r < block_h && equal; ++r) {
                int top_row = layer + r;
                int bottom_row = rows - layer - block_h + r;
                const int *top_ptr = grid + top_row * cols;
                const int *bottom_ptr = grid + bottom_row * cols;

                for (int c = 0; c < cols; ++c) {
                    if (top_ptr[c] != bottom_ptr[c]) {
                        equal = 0;
                        break;
                    }
                }
            }

            if (equal) {
                int inner = longest_mirror_block_rows(grid, rows, cols, layer + block_h, memo);
                int candidate = inner + 2;
                if (candidate > best) {
                    best = candidate;
                }
            }
        }

        if (memo != 0) {
            memo[layer] = best;
        }
        return best;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int longest_mirror_block_rows(const int *grid, int rows, int cols, int layer, int *memo)
{
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

    if (grid == 0 || rows <= 0 || cols <= 0 || layer < 0 || layer > rows) {
        return 0;
    }

    int remaining_rows = rows - 2 * layer;
    if (remaining_rows <= 0) {
        return 0;
    }
    if (remaining_rows == 1) {
        return 1;
    }

    if (memo != 0 && memo[layer] >= 0) {
        return memo[layer];
    }

    int best = 1;

    for (int block_h = 1; block_h <= remaining_rows / 2; ++block_h) {
        int equal = 1;

        for (int r = 0; r < block_h && equal; ++r) {
            int top_row = layer + r;
            int bottom_row = rows - layer - block_h + r;

            const int32_t *top_ptr = (const int32_t *)(grid + top_row * cols);
            const int32_t *bottom_ptr = (const int32_t *)(grid + bottom_row * cols);

            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t vtop = __riscv_vle32_v_i32m1(top_ptr + c, vl);
                vint32m1_t vbot = __riscv_vle32_v_i32m1(bottom_ptr + c, vl);

                vbool32_t neq = __riscv_vmsne_vv_i32m1_b32(vtop, vbot, vl);
                if (__riscv_vcpop_m_b32(neq, vl) != 0) {
                    equal = 0;
                    break;
                }

                c += (int)vl;
            }
        }

        if (equal) {
            int inner = longest_mirror_block_rows(grid, rows, cols, layer + block_h, memo);
            int candidate = inner + 2;
            if (candidate > best) {
                best = candidate;
            }
        }
    }

    if (memo != 0) {
        memo[layer] = best;
    }
    return best;
}
