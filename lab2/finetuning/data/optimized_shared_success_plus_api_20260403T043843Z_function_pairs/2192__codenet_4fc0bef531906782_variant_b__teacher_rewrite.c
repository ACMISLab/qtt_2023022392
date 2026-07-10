/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2192
 * Dataset record id: teacher::codenet_4fc0bef531906782_variant_b::grounded_direct_v1
 * sample_id: codenet_4fc0bef531906782_variant_b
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
void accumulate_zero_tiles_prefix(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *tile_prefix) {
    if (!matrix || !tile_prefix || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;
    int running = 0;

    for (int tr = 0; tr < tile_rows; ++tr) {
        int r0 = tr * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int tc = 0; tc < tile_cols; ++tc) {
            int c0 = tc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int zero_count = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                for (int c = c0; c < c1; ++c) {
                    if (row_ptr[c] == 0) {
                        zero_count += 1;
                    }
                }
            }

            running += zero_count;
            tile_prefix[tr * tile_cols + tc] = running;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_zero_tiles_prefix(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *tile_prefix)
{
    if (!matrix || !tile_prefix || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0) {
        return;
    }

    int tile_rows = (rows + tile_h - 1) / tile_h;
    int tile_cols = (cols + tile_w - 1) / tile_w;
    int running = 0;

    for (int tr = 0; tr < tile_rows; ++tr) {
        int r0 = tr * tile_h;
        int r1 = r0 + tile_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int tc = 0; tc < tile_cols; ++tc) {
            int c0 = tc * tile_w;
            int c1 = c0 + tile_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int zero_count = 0;
            for (int r = r0; r < r1; ++r) {
                const int *row_ptr = matrix + r * cols;
                int c = c0;
                while (c < c1) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c1 - c));
                    vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row_ptr + c), vl);
                    vbool32_t mzero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                    zero_count += (int)__riscv_vcpop_m_b32(mzero, vl);
                    c += (int)vl;
                }
            }

            running += zero_count;
            tile_prefix[tr * tile_cols + tc] = running;
        }
    }
}
