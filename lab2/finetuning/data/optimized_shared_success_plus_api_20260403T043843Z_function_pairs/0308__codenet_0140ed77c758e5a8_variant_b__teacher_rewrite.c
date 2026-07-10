/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0308
 * Dataset record id: teacher::codenet_0140ed77c758e5a8_variant_b::grounded_direct_v1
 * sample_id: codenet_0140ed77c758e5a8_variant_b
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
long long strided_neighborhood_score(const int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows < 3 || cols < 3 || d <= 0) {
        return 0;
    }

    long long ans = 0;
    for (int r = 1; r < rows - 1; r += d) {
        for (int c = 1; c < cols - 1; c += d) {
            long long local = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    local += (long long)matrix[base + (c + dc)];
                }
            }
            long long center = matrix[r * cols + c];
            ans += (local - 9LL * center) * d;
        }
    }

    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long strided_neighborhood_score(const int *matrix, int rows, int cols, int d)
{
    if (matrix == 0 || rows < 3 || cols < 3 || d <= 0) {
        return 0;
    }

    ptrdiff_t col_stride = (ptrdiff_t)d * (ptrdiff_t)sizeof(int);
    long long ans = 0;

    for (int r = 1; r < rows - 1; r += d) {
        int ccount = (cols + d - 3) / d;
        if (ccount <= 0) {
            continue;
        }

        size_t vlmax = __riscv_vsetvl_e32mf2((size_t)ccount);
        vint64m1_t vacc = __riscv_vmv_v_x_i64m1(0, vlmax);

        int pos = 0;
        for (; pos + (int)vlmax <= ccount; pos += (int)vlmax) {
            int c = 1 + pos * d;
            size_t vl = vlmax;

            vint64m1_t vlocal = __riscv_vmv_v_x_i64m1(0, vl);

            const int *rowm1 = matrix + (ptrdiff_t)(r - 1) * cols + (c - 1);
            const int *row0 = matrix + (ptrdiff_t)r * cols + (c - 1);
            const int *rowp1 = matrix + (ptrdiff_t)(r + 1) * cols + (c - 1);

            vint32mf2_t v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 0), col_stride, vl);
            vint32mf2_t v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 1), col_stride, vl);
            vint32mf2_t v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 0), col_stride, vl);
            v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 1), col_stride, vl);
            v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 0), col_stride, vl);
            v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 1), col_stride, vl);
            v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            vint32mf2_t vcenter32 = __riscv_vlse32_v_i32mf2((const int32_t *)(matrix + (ptrdiff_t)r * cols + c), col_stride, vl);
            vint64m1_t vcenter = __riscv_vwadd_vx_i64m1(vcenter32, 0, vl);

            vint64m1_t vterm = __riscv_vsub_vv_i64m1(vlocal, __riscv_vmul_vx_i64m1(vcenter, 9, vl), vl);
            vterm = __riscv_vmul_vx_i64m1(vterm, (long long)d, vl);

            vacc = __riscv_vadd_vv_i64m1(vacc, vterm, vl);
        }

        long long row_sum = 0;
        {
            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
            int64_t tmp[1];
            __riscv_vse64_v_i64m1(tmp, vred, 1);
            row_sum += (long long)tmp[0];
        }

        int remaining = ccount - pos;
        if (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32mf2((size_t)remaining);
            int c = 1 + pos * d;

            vint64m1_t vlocal = __riscv_vmv_v_x_i64m1(0, vl);

            const int *rowm1 = matrix + (ptrdiff_t)(r - 1) * cols + (c - 1);
            const int *row0 = matrix + (ptrdiff_t)r * cols + (c - 1);
            const int *rowp1 = matrix + (ptrdiff_t)(r + 1) * cols + (c - 1);

            vint32mf2_t v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 0), col_stride, vl);
            vint32mf2_t v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 1), col_stride, vl);
            vint32mf2_t v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowm1 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 0), col_stride, vl);
            v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 1), col_stride, vl);
            v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(row0 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            v0 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 0), col_stride, vl);
            v1 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 1), col_stride, vl);
            v2 = __riscv_vlse32_v_i32mf2((const int32_t *)(rowp1 + 2), col_stride, vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v0, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v1, 0, vl), vl);
            vlocal = __riscv_vadd_vv_i64m1(vlocal, __riscv_vwadd_vx_i64m1(v2, 0, vl), vl);

            vint32mf2_t vcenter32 = __riscv_vlse32_v_i32mf2((const int32_t *)(matrix + (ptrdiff_t)r * cols + c), col_stride, vl);
            vint64m1_t vcenter = __riscv_vwadd_vx_i64m1(vcenter32, 0, vl);

            vint64m1_t vterm = __riscv_vsub_vv_i64m1(vlocal, __riscv_vmul_vx_i64m1(vcenter, 9, vl), vl);
            vterm = __riscv_vmul_vx_i64m1(vterm, (long long)d, vl);

            vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vterm, __riscv_vmv_v_x_i64m1(0, vl), vl);
            int64_t tmp[1];
            __riscv_vse64_v_i64m1(tmp, vred, 1);
            row_sum += (long long)tmp[0];
        }

        ans += row_sum;
    }

    return ans;
}
