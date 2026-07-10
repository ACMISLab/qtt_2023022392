/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3793
 * Dataset record id: teacher::codenet_91ac335d289556cb_variant_b::grounded_direct_v1
 * sample_id: codenet_91ac335d289556cb_variant_b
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
int compute_stencil_and_validate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int row_ok = 1;
    int col_ok = 1;

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int sum = 0;
            sum += src[(i - 1) * src_stride + (j - 1)];
            sum += src[(i - 1) * src_stride + j];
            sum += src[(i - 1) * src_stride + (j + 1)];
            sum += src[i * src_stride + (j - 1)];
            sum += src[i * src_stride + j];
            sum += src[i * src_stride + (j + 1)];
            sum += src[(i + 1) * src_stride + (j - 1)];
            sum += src[(i + 1) * src_stride + j];
            sum += src[(i + 1) * src_stride + (j + 1)];
            dst[i * dst_stride + j] = sum;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 2; ++j) {
            if (dst[i * dst_stride + j] > dst[i * dst_stride + j + 1]) {
                row_ok = 0;
                break;
            }
        }
        if (!row_ok) {
            break;
        }
    }

    for (int j = 1; j < cols - 1; ++j) {
        for (int i = 1; i < rows - 2; ++i) {
            if (dst[i * dst_stride + j] > dst[(i + 1) * dst_stride + j]) {
                col_ok = 0;
                break;
            }
        }
        if (!col_ok) {
            break;
        }
    }

    return row_ok && col_ok;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stencil_and_validate(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int row_ok = 1;
    int col_ok = 1;

    for (int i = 1; i < rows - 1; ++i) {
        const int *prev = src + (i - 1) * src_stride;
        const int *curr = src + i * src_stride;
        const int *next = src + (i + 1) * src_stride;
        int *out = dst + i * dst_stride;

        int j = 1;
        const int limit = cols - 1; /* process j in [1, cols-2] */
        while (j < limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j));

            vint32m1_t p0 = __riscv_vle32_v_i32m1((const int32_t *)(prev + (j - 1)), vl);
            vint32m1_t p1 = __riscv_vle32_v_i32m1((const int32_t *)(prev + j), vl);
            vint32m1_t p2 = __riscv_vle32_v_i32m1((const int32_t *)(prev + (j + 1)), vl);

            vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(curr + (j - 1)), vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(curr + j), vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(curr + (j + 1)), vl);

            vint32m1_t n0 = __riscv_vle32_v_i32m1((const int32_t *)(next + (j - 1)), vl);
            vint32m1_t n1 = __riscv_vle32_v_i32m1((const int32_t *)(next + j), vl);
            vint32m1_t n2 = __riscv_vle32_v_i32m1((const int32_t *)(next + (j + 1)), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(p0, p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, p2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, c2, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n0, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, n2, vl);

            __riscv_vse32_v_i32m1((int32_t *)(out + j), sum, vl);
            j += (int)vl;
        }
    }

    const int row_cmp_limit = cols - 2;
    for (int i = 1; i < rows - 1 && row_ok; ++i) {
        const int *row = dst + i * dst_stride;
        int j = 1;
        while (j < row_cmp_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(row_cmp_limit - j));
            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(row + j), vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(row + j + 1), vl);
            if (__riscv_vfirst_m_b32(__riscv_vmslt_vv_i32m1_b32(vb, va, vl), vl) >= 0) {
                row_ok = 0;
                break;
            }
            j += (int)vl;
        }
    }

    const int col_cmp_limit = rows - 2;
    const ptrdiff_t dst_byte_stride = (ptrdiff_t)dst_stride * (ptrdiff_t)sizeof(int);
    for (int j = 1; j < cols - 1 && col_ok; ++j) {
        int i = 1;
        while (i < col_cmp_limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(col_cmp_limit - i));
            const int *col = dst + i * dst_stride + j;
            vint32m1_t va = __riscv_vlse32_v_i32m1(col, dst_byte_stride, vl);
            vint32m1_t vb = __riscv_vlse32_v_i32m1(col + dst_stride, dst_byte_stride, vl);
            if (__riscv_vfirst_m_b32(__riscv_vmslt_vv_i32m1_b32(vb, va, vl), vl) >= 0) {
                col_ok = 0;
                break;
            }
            i += (int)vl;
        }
    }

    return row_ok && col_ok;
}
