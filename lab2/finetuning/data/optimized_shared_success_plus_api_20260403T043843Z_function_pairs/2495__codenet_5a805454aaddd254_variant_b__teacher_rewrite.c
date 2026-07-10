/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2495
 * Dataset record id: teacher::codenet_5a805454aaddd254_variant_b::grounded_direct_v1
 * sample_id: codenet_5a805454aaddd254_variant_b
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
void block_rank_filter_desc(int rows, int cols, int block_h, int block_w, int grid[rows][cols]) {
    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int passes = (r_end - br) + (c_end - bc);
            for (int pass = 0; pass < passes; ++pass) {
                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c + 1 < c_end; ++c) {
                        int a = grid[r][c];
                        int b = grid[r][c + 1];
                        if (a < b) {
                            grid[r][c] = b;
                            grid[r][c + 1] = a;
                        }
                    }
                }

                for (int c = bc; c < c_end; ++c) {
                    for (int r = br; r + 1 < r_end; ++r) {
                        int a = grid[r][c];
                        int b = grid[r + 1][c];
                        if (a < b) {
                            grid[r][c] = b;
                            grid[r + 1][c] = a;
                        }
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_rank_filter_desc(int rows, int cols, int block_h, int block_w, int grid[rows][cols])
{
    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);

    for (int br = 0; br < rows; br += block_h) {
        int r_end = br + block_h;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block_w) {
            int c_end = bc + block_w;
            if (c_end > cols) {
                c_end = cols;
            }

            int passes = (r_end - br) + (c_end - bc);
            for (int pass = 0; pass < passes; ++pass) {
                for (int c = bc; c + 1 < c_end; ++c) {
                    for (int r = br; r < r_end; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(r_end - r));
                        int32_t *col0 = (int32_t *)&grid[r][c];
                        int32_t *col1 = (int32_t *)&grid[r][c + 1];

                        vint32m1_t va = __riscv_vlse32_v_i32m1(col0, row_stride_bytes, vl);
                        vint32m1_t vb = __riscv_vlse32_v_i32m1(col1, row_stride_bytes, vl);

                        vint32m1_t v_hi = __riscv_vmax_vv_i32m1(va, vb, vl);
                        vint32m1_t v_lo = __riscv_vmin_vv_i32m1(va, vb, vl);

                        __riscv_vsse32_v_i32m1(col0, row_stride_bytes, v_hi, vl);
                        __riscv_vsse32_v_i32m1(col1, row_stride_bytes, v_lo, vl);
                        r += (int)vl;
                    }
                }

                for (int r = br; r + 1 < r_end; ++r) {
                    for (int c = bc; c < c_end; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - c));

                        const int32_t *row0 = (const int32_t *)&grid[r][c];
                        const int32_t *row1 = (const int32_t *)&grid[r + 1][c];
                        vint32m1_t va = __riscv_vle32_v_i32m1(row0, vl);
                        vint32m1_t vb = __riscv_vle32_v_i32m1(row1, vl);

                        vint32m1_t v_hi = __riscv_vmax_vv_i32m1(va, vb, vl);
                        vint32m1_t v_lo = __riscv_vmin_vv_i32m1(va, vb, vl);

                        __riscv_vse32_v_i32m1((int32_t *)&grid[r][c], v_hi, vl);
                        __riscv_vse32_v_i32m1((int32_t *)&grid[r + 1][c], v_lo, vl);
                        c += (int)vl;
                    }
                }
            }
        }
    }
}
