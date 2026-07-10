/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1382
 * Dataset record id: teacher::codenet_31868098d5c94e5a_variant_b::grounded_direct_v1
 * sample_id: codenet_31868098d5c94e5a_variant_b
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
void mirrored_cross_sum(const int *src, int *dst, int rows, int cols) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        const int *row_begin = src + r * cols;
        const int *p = row_begin;
        int c = 0;

        while (c < cols) {
            ++p;
            ++c;
        }
        --p;

        int out_c = 0;
        while (out_c < cols) {
            int center = *p;
            int left = (p > row_begin) ? *(p - 1) : center;
            int right = (p < row_begin + cols - 1) ? *(p + 1) : center;
            int up = (r > 0) ? *(p - cols) : center;
            int down = (r + 1 < rows) ? *(p + cols) : center;

            dst[r * cols + out_c] = center + left + right + up + down;

            if (p > row_begin) {
                --p;
            }
            ++out_c;
        }

        ++r;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mirrored_cross_sum(const int *src, int *dst, int rows, int cols)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        const int *row = src + r * cols;
        int *dst_row = dst + r * cols;

        if (cols == 1) {
            int center = row[0];
            int up = (r > 0) ? *(row - cols) : center;
            int down = (r + 1 < rows) ? *(row + cols) : center;
            dst_row[0] = center + center + center + up + down;
            ++r;
            continue;
        }

        if (cols == 2) {
            int c0 = row[0];
            int c1 = row[1];

            int up0 = (r > 0) ? *(row - cols + 0) : c0;
            int dn0 = (r + 1 < rows) ? *(row + cols + 0) : c0;
            int up1 = (r > 0) ? *(row - cols + 1) : c1;
            int dn1 = (r + 1 < rows) ? *(row + cols + 1) : c1;

            dst_row[1] = c0 + c0 + c1 + up0 + dn0;
            dst_row[0] = c1 + c0 + c1 + up1 + dn1;
            ++r;
            continue;
        }

        {
            int j = 0;
            int center = row[j];
            int right = row[j + 1];
            int up = (r > 0) ? *(row - cols + j) : center;
            int down = (r + 1 < rows) ? *(row + cols + j) : center;
            dst_row[cols - 1 - j] = center + center + right + up + down;
        }
        {
            int j = cols - 1;
            int center = row[j];
            int left = row[j - 1];
            int up = (r > 0) ? *(row - cols + j) : center;
            int down = (r + 1 < rows) ? *(row + cols + j) : center;
            dst_row[cols - 1 - j] = center + left + center + up + down;
        }

        int idx = 1;
        int interior_end = cols - 2;
        while (idx <= interior_end) {
            size_t remaining = (size_t)(interior_end - idx + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            const int32_t *base = (const int32_t *)(row + idx);
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(base, vl);
            vint32m1_t vleft = __riscv_vle32_v_i32m1(base - 1, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(base + 1, vl);

            vint32m1_t vup;
            if (r > 0) {
                vup = __riscv_vle32_v_i32m1((const int32_t *)(row - cols + idx), vl);
            } else {
                vup = vcenter;
            }

            vint32m1_t vdown;
            if (r + 1 < rows) {
                vdown = __riscv_vle32_v_i32m1((const int32_t *)(row + cols + idx), vl);
            } else {
                vdown = vcenter;
            }

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(dst_row + (cols - 1 - idx)),
                                  -(ptrdiff_t)sizeof(int32_t),
                                  vsum,
                                  vl);

            idx += (int)vl;
        }

        ++r;
    }
}
