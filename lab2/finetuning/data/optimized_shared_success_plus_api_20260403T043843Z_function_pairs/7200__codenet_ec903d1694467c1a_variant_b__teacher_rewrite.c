/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7200
 * Dataset record id: teacher::codenet_ec903d1694467c1a_variant_b::whitelist_strict_v1
 * sample_id: codenet_ec903d1694467c1a_variant_b
 * split: val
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
void reverse_column_neighborhood_sum(const int *src, int *dst, int rows, int cols)
{
    int r, c;
    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            int mc = cols - 1 - c;
            int sum = src[r * cols + mc];

            if (r > 0) sum += src[(r - 1) * cols + mc];
            if (r + 1 < rows) sum += src[(r + 1) * cols + mc];
            if (mc > 0) sum += src[r * cols + (mc - 1)];
            if (mc + 1 < cols) sum += src[r * cols + (mc + 1)];

            dst[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void reverse_column_neighborhood_sum(const int *src, int *dst, int rows, int cols)
{
    if (rows <= 0 || cols <= 0) return;

    for (int r = 0; r < rows; ++r) {
        const int *row = src + (size_t)r * (size_t)cols;
        const int *up = (r > 0) ? (row - cols) : (const int *)0;
        const int *dn = (r + 1 < rows) ? (row + cols) : (const int *)0;
        int *out = dst + (size_t)r * (size_t)cols;

        if (cols == 1) {
            int sum = row[0];
            if (up) sum += up[0];
            if (dn) sum += dn[0];
            out[0] = sum;
            continue;
        }

        {
            int mc = cols - 1;
            int sum = row[mc];
            if (up) sum += up[mc];
            if (dn) sum += dn[mc];
            sum += row[mc - 1];
            out[0] = sum;
        }

        {
            int mc = 0;
            int sum = row[mc];
            if (up) sum += up[mc];
            if (dn) sum += dn[mc];
            sum += row[mc + 1];
            out[cols - 1] = sum;
        }

        if (cols <= 2) continue;

        const ptrdiff_t stride = -(ptrdiff_t)sizeof(int);
        int mc_hi = cols - 2;
        while (mc_hi >= 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)mc_hi);

            const int *base = row + mc_hi;
            vint32m1_t vcur = __riscv_vlse32_v_i32m1((const int32_t *)base, stride, vl);
            vint32m1_t vleft = __riscv_vlse32_v_i32m1((const int32_t *)(base - 1), stride, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1((const int32_t *)(base + 1), stride, vl);

            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

            if (up) {
                vint32m1_t vup = __riscv_vlse32_v_i32m1((const int32_t *)(up + mc_hi), stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
            }
            if (dn) {
                vint32m1_t vdn = __riscv_vlse32_v_i32m1((const int32_t *)(dn + mc_hi), stride, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vdn, vl);
            }

            const int c0 = cols - 1 - mc_hi;
            __riscv_vse32_v_i32m1((int32_t *)(out + c0), vsum, vl);
            mc_hi -= (int)vl;
        }
    }
}
