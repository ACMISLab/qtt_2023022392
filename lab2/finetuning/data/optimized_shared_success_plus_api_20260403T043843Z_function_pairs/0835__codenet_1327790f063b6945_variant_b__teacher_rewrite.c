/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0835
 * Dataset record id: teacher::codenet_1327790f063b6945_variant_b::grounded_direct_v1
 * sample_id: codenet_1327790f063b6945_variant_b
 * split: train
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
void matrix_neighborhood_blend(const int *src, int *dst, int rows, int cols, int stride)
{
    int block_r, block_c, r, c;
    const int block = 16;

    for (block_r = 0; block_r < rows; block_r += block) {
        int r_limit = block_r + block;
        if (r_limit > rows) {
            r_limit = rows;
        }

        for (block_c = 0; block_c < cols; block_c += block) {
            int c_limit = block_c + block;
            if (c_limit > cols) {
                c_limit = cols;
            }

            for (r = block_r; r < r_limit; ++r) {
                int row_base = r * stride;
                int row_up = (r > 0) ? (r - 1) * stride : row_base;
                int row_dn = (r + 1 < rows) ? (r + 1) * stride : row_base;

                for (c = block_c; c < c_limit; ++c) {
                    int c_left = (c > 0) ? (c - 1) : c;
                    int c_right = (c + 1 < cols) ? (c + 1) : c;

                    int sum = 0;
                    sum += src[row_up + c_left];
                    sum += src[row_up + c];
                    sum += src[row_up + c_right];
                    sum += src[row_base + c_left];
                    sum += src[row_base + c];
                    sum += src[row_base + c_right];
                    sum += src[row_dn + c_left];
                    sum += src[row_dn + c];
                    sum += src[row_dn + c_right];

                    dst[row_base + c] = (sum + 4) / 9;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_neighborhood_blend(const int *src, int *dst, int rows, int cols, int stride)
{
    for (int r = 0; r < rows; ++r) {
        int row_base = r * stride;
        int row_up = (r > 0) ? (row_base - stride) : row_base;
        int row_dn = (r + 1 < rows) ? (row_base + stride) : row_base;

        if (cols <= 0) {
            continue;
        }

        if (cols == 1) {
            int sum = 0;
            sum += src[row_up];
            sum += src[row_up];
            sum += src[row_up];
            sum += src[row_base];
            sum += src[row_base];
            sum += src[row_base];
            sum += src[row_dn];
            sum += src[row_dn];
            sum += src[row_dn];
            dst[row_base] = (sum + 4) / 9;
            continue;
        }

        {
            int sum = 0;
            sum += src[row_up];
            sum += src[row_up];
            sum += src[row_up + 1];
            sum += src[row_base];
            sum += src[row_base];
            sum += src[row_base + 1];
            sum += src[row_dn];
            sum += src[row_dn];
            sum += src[row_dn + 1];
            dst[row_base] = (sum + 4) / 9;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t up_l = __riscv_vle32_v_i32m1(src + row_up + c - 1, vl);
            vint32m1_t up_m = __riscv_vle32_v_i32m1(src + row_up + c, vl);
            vint32m1_t up_r = __riscv_vle32_v_i32m1(src + row_up + c + 1, vl);

            vint32m1_t md_l = __riscv_vle32_v_i32m1(src + row_base + c - 1, vl);
            vint32m1_t md_m = __riscv_vle32_v_i32m1(src + row_base + c, vl);
            vint32m1_t md_r = __riscv_vle32_v_i32m1(src + row_base + c + 1, vl);

            vint32m1_t dn_l = __riscv_vle32_v_i32m1(src + row_dn + c - 1, vl);
            vint32m1_t dn_m = __riscv_vle32_v_i32m1(src + row_dn + c, vl);
            vint32m1_t dn_r = __riscv_vle32_v_i32m1(src + row_dn + c + 1, vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, up_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, md_r, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_l, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_m, vl);
            sum = __riscv_vadd_vv_i32m1(sum, dn_r, vl);
            sum = __riscv_vadd_vx_i32m1(sum, 4, vl);
            sum = __riscv_vdiv_vx_i32m1(sum, 9, vl);
            __riscv_vse32_v_i32m1(dst + row_base + c, sum, vl);

            c += (int)vl;
        }

        {
            int last = cols - 1;
            int sum = 0;
            sum += src[row_up + last - 1];
            sum += src[row_up + last];
            sum += src[row_up + last];
            sum += src[row_base + last - 1];
            sum += src[row_base + last];
            sum += src[row_base + last];
            sum += src[row_dn + last - 1];
            sum += src[row_dn + last];
            sum += src[row_dn + last];
            dst[row_base + last] = (sum + 4) / 9;
        }
    }
}
