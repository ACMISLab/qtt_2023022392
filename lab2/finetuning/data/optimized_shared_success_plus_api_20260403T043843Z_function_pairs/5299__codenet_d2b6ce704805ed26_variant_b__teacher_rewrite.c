/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5299
 * Dataset record id: teacher::codenet_d2b6ce704805ed26_variant_b::grounded_direct_v1
 * sample_id: codenet_d2b6ce704805ed26_variant_b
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
void mark_dense_neighborhoods(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[i * dst_stride + j] = 1;
        }
    }

    for (int i = 0; i < rows; ++i) {
        dst[i * dst_stride] = 0;
        if (cols > 1) {
            dst[i * dst_stride + (cols - 1)] = 0;
        }
    }

    for (int j = 0; j < cols; ++j) {
        dst[j] = 0;
        if (rows > 1) {
            dst[(rows - 1) * dst_stride + j] = 0;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        for (int j = 1; j < cols - 1; ++j) {
            int center = src[i * src_stride + j];
            int neighborhood_sum = 0;

            for (int di = -1; di <= 1; ++di) {
                int row_base = (i + di) * src_stride;
                for (int dj = -1; dj <= 1; ++dj) {
                    neighborhood_sum += src[row_base + (j + dj)];
                }
            }

            if (neighborhood_sum < center * 5) {
                dst[i * dst_stride + j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_dense_neighborhoods(const int *src, int *dst, int rows, int cols, int src_stride, int dst_stride)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (int i = 0; i < rows; ++i) {
        int *drow = dst + i * dst_stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v_one = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + j), v_one, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < rows; ++i) {
        int *drow = dst + i * dst_stride;
        drow[0] = 0;
        if (cols > 1) {
            drow[cols - 1] = 0;
        }
    }

    {
        int *top = dst;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(top + j), v_zero, vl);
            j += (int)vl;
        }
    }

    if (rows > 1) {
        int *bottom = dst + (rows - 1) * dst_stride;
        int j = 0;
        while (j < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - j));
            vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(bottom + j), v_zero, vl);
            j += (int)vl;
        }
    }

    for (int i = 1; i < rows - 1; ++i) {
        const int *row_prev = src + (i - 1) * src_stride;
        const int *row_cur = src + i * src_stride;
        const int *row_next = src + (i + 1) * src_stride;
        int *drow = dst + i * dst_stride;
        int j = 1;

        while (j < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j - 1)), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + j), vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(row_prev + (j + 1)), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j - 1)), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + j), vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(row_cur + (j + 1)), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j - 1)), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + j), vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(row_next + (j + 1)), vl);

            vint32m1_t s0 = __riscv_vadd_vv_i32m1(v00, v01, vl);
            s0 = __riscv_vadd_vv_i32m1(s0, v02, vl);
            vint32m1_t s1 = __riscv_vadd_vv_i32m1(v10, v11, vl);
            s1 = __riscv_vadd_vv_i32m1(s1, v12, vl);
            vint32m1_t s2 = __riscv_vadd_vv_i32m1(v20, v21, vl);
            s2 = __riscv_vadd_vv_i32m1(s2, v22, vl);

            vint32m1_t neighborhood_sum = __riscv_vadd_vv_i32m1(s0, s1, vl);
            neighborhood_sum = __riscv_vadd_vv_i32m1(neighborhood_sum, s2, vl);
            vint32m1_t center_mul_5 = __riscv_vmul_vx_i32m1(v11, 5, vl);

            vbool32_t m_lt = __riscv_vmslt_vv_i32m1_b32(neighborhood_sum, center_mul_5, vl);
            if (__riscv_vfirst_m_b32(m_lt, vl) >= 0) {
                vint32m1_t v_zero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1_m(m_lt, (int32_t *)(drow + j), v_zero, vl);
            }

            j += (int)vl;
        }
    }
}
