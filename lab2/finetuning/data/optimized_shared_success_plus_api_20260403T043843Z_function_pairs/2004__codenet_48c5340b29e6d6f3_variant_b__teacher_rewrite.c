/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2004
 * Dataset record id: teacher::codenet_48c5340b29e6d6f3_variant_b::grounded_direct_v1
 * sample_id: codenet_48c5340b29e6d6f3_variant_b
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
int evaluate_block_contrast(const int *mat, int rows, int cols, int stride, int block_h, int block_w)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h < 2 || block_w < 2) {
        return -1;
    }

    int tile_row = 0;
    int failures = 0;

    while (tile_row + block_h <= rows) {
        int tile_col = 0;
        int best_contrast = -2147483647 - 1;
        int backup_contrast = -2147483647 - 1;

        while (tile_col + block_w <= cols) {
            int r = 0;
            int center_sum = 0;
            int border_sum = 0;

            while (r < block_h) {
                int c = 0;
                int base = (tile_row + r) * stride + tile_col;

                while (c < block_w) {
                    int v = mat[base + c];
                    if (r == 0 || r == block_h - 1 || c == 0 || c == block_w - 1) {
                        border_sum += v;
                    } else {
                        center_sum += v;
                    }
                    c++;
                }
                r++;
            }

            int contrast = center_sum - border_sum;

            if (contrast > best_contrast) {
                best_contrast = contrast;
                tile_col += block_w;
                continue;
            }
            if (contrast > backup_contrast) {
                backup_contrast = contrast;
                tile_col += block_w;
                continue;
            }

            failures++;
            tile_col += block_w;
        }

        tile_row += block_h;
    }

    return failures;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_block_contrast(const int *mat, int rows, int cols, int stride, int block_h, int block_w)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || block_h < 2 || block_w < 2) {
        return -1;
    }

    int tile_row = 0;
    int failures = 0;

    while (tile_row + block_h <= rows) {
        int tile_col = 0;
        int best_contrast = (-2147483647 - 1);
        int backup_contrast = (-2147483647 - 1);

        while (tile_col + block_w <= cols) {
            int border_lr = 0;

            const int *top = mat + (ptrdiff_t)tile_row * (ptrdiff_t)stride + tile_col;
            const int *bottom = mat + (ptrdiff_t)(tile_row + block_h - 1) * (ptrdiff_t)stride + tile_col;

            size_t vlmax_w = __riscv_vsetvl_e32m1((size_t)block_w);
            vint32m1_t vborder = __riscv_vmv_v_x_i32m1(0, vlmax_w);

            for (int c = 0; c < block_w; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(block_w - c));
                vint32m1_t v0 = __riscv_vle32_v_i32m1(top + c, vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1(bottom + c, vl);
                vborder = __riscv_vadd_vv_i32m1(vborder, v0, vl);
                vborder = __riscv_vadd_vv_i32m1(vborder, v1, vl);
                c += (int)vl;
            }

            vint32m1_t vzero_w = __riscv_vmv_v_x_i32m1(0, vlmax_w);
            vint32m1_t vborder_red = __riscv_vredsum_vs_i32m1_i32m1(vborder, vzero_w, vlmax_w);
            int border_rows_sum = __riscv_vmv_x_s_i32m1_i32(vborder_red);

            int center_middle_sum = 0;

            if (block_h > 2) {
                int inner_rows = block_h - 2;

                if (block_w > 2) {
                    int inner_cols = block_w - 2;
                    size_t vlmax_c = __riscv_vsetvl_e32m1((size_t)inner_cols);
                    vint32m1_t vcenter = __riscv_vmv_v_x_i32m1(0, vlmax_c);

                    for (int r = 0; r < inner_rows; ++r) {
                        const int *row = mat + (ptrdiff_t)(tile_row + 1 + r) * (ptrdiff_t)stride + tile_col;
                        border_lr += row[0] + row[block_w - 1];

                        for (int c = 0; c < inner_cols; ) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(inner_cols - c));
                            vint32m1_t v = __riscv_vle32_v_i32m1(row + 1 + c, vl);
                            vcenter = __riscv_vadd_vv_i32m1(vcenter, v, vl);
                            c += (int)vl;
                        }
                    }

                    vint32m1_t vzero_c = __riscv_vmv_v_x_i32m1(0, vlmax_c);
                    vint32m1_t vcenter_red = __riscv_vredsum_vs_i32m1_i32m1(vcenter, vzero_c, vlmax_c);
                    center_middle_sum = __riscv_vmv_x_s_i32m1_i32(vcenter_red);
                } else {
                    for (int r = 0; r < inner_rows; ++r) {
                        const int *row = mat + (ptrdiff_t)(tile_row + 1 + r) * (ptrdiff_t)stride + tile_col;
                        border_lr += row[0] + row[block_w - 1];
                    }
                }
            }

            int border_sum = border_rows_sum + border_lr;
            int contrast = center_middle_sum - border_sum;

            if (contrast > best_contrast) {
                best_contrast = contrast;
                tile_col += block_w;
                continue;
            }
            if (contrast > backup_contrast) {
                backup_contrast = contrast;
                tile_col += block_w;
                continue;
            }

            failures++;
            tile_col += block_w;
        }

        tile_row += block_h;
    }

    return failures;
}
