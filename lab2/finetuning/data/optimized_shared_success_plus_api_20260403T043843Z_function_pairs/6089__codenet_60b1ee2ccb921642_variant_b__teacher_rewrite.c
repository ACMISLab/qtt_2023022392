/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6089
 * Dataset record id: teacher::codenet_60b1ee2ccb921642_variant_b::whitelist_strict_v1
 * sample_id: codenet_60b1ee2ccb921642_variant_b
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
int matrix_has_ordered_rows_and_local_balance(const int *mat, int rows, int cols, int stride, int tolerance) {
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || tolerance < 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 1; c < cols; ++c) {
            if (mat[base + c] < mat[base + c - 1]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (mat[r * stride + c] < mat[(r - 1) * stride + c]) {
                return 0;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        int base = r * stride;
        for (int c = 1; c < cols - 1; ++c) {
            long long center = (long long)mat[base + c];
            long long neighbor_sum =
                (long long)mat[base + c - 1] +
                (long long)mat[base + c + 1] +
                (long long)mat[(r - 1) * stride + c] +
                (long long)mat[(r + 1) * stride + c];

            long long diff = neighbor_sum - 4LL * center;
            if (diff < 0) {
                diff = -diff;
            }
            if (diff > (long long)tolerance) {
                return 0;
            }
        }
    }

    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_has_ordered_rows_and_local_balance(const int *mat, int rows, int cols, int stride, int tolerance)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || tolerance < 0) {
        return 0;
    }

    const ptrdiff_t elem_stride = (ptrdiff_t)stride;
    const ptrdiff_t row_byte_stride = elem_stride * (ptrdiff_t)sizeof(int);

    for (int r = 0; r < rows; ++r) {
        const int32_t *row = (const int32_t *)(mat + (ptrdiff_t)r * elem_stride);
        for (int c = 1; c < cols; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vcur = __riscv_vle32_v_i32m1(row + c, vl);
            const vint32m1_t vprev = __riscv_vle32_v_i32m1(row + c - 1, vl);
            const vbool32_t m_fail = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            if (__riscv_vfirst_m_b32(m_fail, vl) >= 0) {
                return 0;
            }
            c += (int)vl;
        }
    }

    for (int c = 0; c < cols; ++c) {
        int r = 1;
        while (r < rows) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r));
            const int32_t *curp = (const int32_t *)(mat + (ptrdiff_t)r * elem_stride + c);
            const int32_t *prevp = (const int32_t *)(mat + (ptrdiff_t)(r - 1) * elem_stride + c);
            const vint32m1_t vcur = __riscv_vlse32_v_i32m1(curp, row_byte_stride, vl);
            const vint32m1_t vprev = __riscv_vlse32_v_i32m1(prevp, row_byte_stride, vl);
            const vbool32_t m_fail = __riscv_vmslt_vv_i32m1_b32(vcur, vprev, vl);
            if (__riscv_vfirst_m_b32(m_fail, vl) >= 0) {
                return 0;
            }
            r += (int)vl;
        }
    }

    const int64_t tol64 = (int64_t)tolerance;
    for (int r = 1; r < rows - 1; ++r) {
        const int32_t *row = (const int32_t *)(mat + (ptrdiff_t)r * elem_stride);
        const int32_t *row_up = (const int32_t *)(mat + (ptrdiff_t)(r - 1) * elem_stride);
        const int32_t *row_dn = (const int32_t *)(mat + (ptrdiff_t)(r + 1) * elem_stride);

        for (int c = 1; c < cols - 1; ) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const vint32m1_t vcenter32 = __riscv_vle32_v_i32m1(row + c, vl);
            const vint32m1_t vleft32 = __riscv_vle32_v_i32m1(row + c - 1, vl);
            const vint32m1_t vright32 = __riscv_vle32_v_i32m1(row + c + 1, vl);
            const vint32m1_t vup32 = __riscv_vle32_v_i32m1(row_up + c, vl);
            const vint32m1_t vdn32 = __riscv_vle32_v_i32m1(row_dn + c, vl);

            const vint64m2_t vcenter = __riscv_vwadd_vx_i64m2(vcenter32, 0, vl);
            const vint64m2_t vleft = __riscv_vwadd_vx_i64m2(vleft32, 0, vl);
            const vint64m2_t vright = __riscv_vwadd_vx_i64m2(vright32, 0, vl);
            const vint64m2_t vup = __riscv_vwadd_vx_i64m2(vup32, 0, vl);
            const vint64m2_t vdn = __riscv_vwadd_vx_i64m2(vdn32, 0, vl);

            vint64m2_t vsum = __riscv_vadd_vv_i64m2(vleft, vright, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vup, vl);
            vsum = __riscv_vadd_vv_i64m2(vsum, vdn, vl);

            const vint64m2_t vcenter4 = __riscv_vmul_vx_i64m2(vcenter, 4, vl);
            const vint64m2_t vdiff = __riscv_vsub_vv_i64m2(vsum, vcenter4, vl);

            const vbool32_t m_neg = __riscv_vmslt_vx_i64m2_b32(vdiff, 0, vl);
            const vint64m2_t vneg = __riscv_vrsub_vx_i64m2(vdiff, 0, vl);
            const vint64m2_t vabs = __riscv_vmerge_vvm_i64m2(vdiff, vneg, m_neg, vl);

            const vbool32_t m_bad = __riscv_vmsgt_vx_i64m2_b32(vabs, tol64, vl);
            if (__riscv_vfirst_m_b32(m_bad, vl) >= 0) {
                return 0;
            }

            c += (int)vl;
        }
    }

    return 1;
}
