/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3347
 * Dataset record id: teacher::codenet_7f84add074c53a49_variant_b::grounded_direct_v1
 * sample_id: codenet_7f84add074c53a49_variant_b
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
int expand_matrix_with_local_features(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int new_rows = rows * 2;
    int new_cols = cols * 2;
    if (src_stride < cols || dst_stride < new_cols) {
        return -1;
    }

    for (int r = 0; r < new_rows; ++r) {
        int *drow = dst + r * dst_stride;
        for (int c = 0; c < new_cols; ++c) {
            drow[c] = 0;
        }
    }

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * src_stride;
        int *drow = dst + r * dst_stride;
        int prefix = 0;
        for (int c = 0; c < cols; ++c) {
            int v = srow[c];
            drow[c] = v;
            prefix += v;
            drow[c + cols] = prefix;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + (r + rows) * dst_stride;
        for (int c = 0; c < cols; ++c) {
            int sum2x2 = src[r * src_stride + c];
            if (r > 0) {
                sum2x2 += src[(r - 1) * src_stride + c];
            }
            if (c > 0) {
                sum2x2 += src[r * src_stride + (c - 1)];
            }
            if (r > 0 && c > 0) {
                sum2x2 += src[(r - 1) * src_stride + (c - 1)];
            }
            drow[c] = sum2x2;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + (r + rows) * dst_stride;
        for (int c = 0; c < cols; ++c) {
            int center = src[r * src_stride + c];
            int right = (c + 1 < cols) ? src[r * src_stride + (c + 1)] : center;
            int down = (r + 1 < rows) ? src[(r + 1) * src_stride + c] : center;
            drow[c + cols] = center + right + down;
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int expand_matrix_with_local_features(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    int new_rows = rows * 2;
    int new_cols = cols * 2;
    if (src_stride < cols || dst_stride < new_cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        const int *srow = src + r * src_stride;
        int *drow = dst + r * dst_stride;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t v = __riscv_vle32_v_i32m1(srow + c, vl);
            __riscv_vse32_v_i32m1(drow + c, v, vl);
            c += (int)vl;
        }

        int prefix = 0;
        for (c = 0; c < cols; ++c) {
            int v = srow[c];
            prefix += v;
            drow[c + cols] = prefix;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + (r + rows) * dst_stride;
        const int *srow = src + r * src_stride;
        if (cols > 0) {
            drow[0] = (r > 0) ? (srow[0] + src[(r - 1) * src_stride]) : srow[0];
        }

        int c = 1;
        if (r == 0) {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(srow + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(srow + c - 1, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                __riscv_vse32_v_i32m1(drow + c, vsum, vl);
                c += (int)vl;
            }
        } else {
            const int *srow_up = src + (r - 1) * src_stride;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vcur = __riscv_vle32_v_i32m1(srow + c, vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1(srow + c - 1, vl);
                vint32m1_t vup = __riscv_vle32_v_i32m1(srow_up + c, vl);
                vint32m1_t vupleft = __riscv_vle32_v_i32m1(srow_up + c - 1, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcur, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vup, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vupleft, vl);
                __riscv_vse32_v_i32m1(drow + c, vsum, vl);
                c += (int)vl;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *drow = dst + (r + rows) * dst_stride;
        const int *srow = src + r * src_stride;
        const int *sdown = (r + 1 < rows) ? (src + (r + 1) * src_stride) : srow;

        int c = 0;
        while (c + 1 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t vcenter = __riscv_vle32_v_i32m1(srow + c, vl);
            vint32m1_t vright = __riscv_vle32_v_i32m1(srow + c + 1, vl);
            vint32m1_t vdown = __riscv_vle32_v_i32m1(sdown + c, vl);
            vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcenter, vright, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vdown, vl);
            __riscv_vse32_v_i32m1(drow + cols + c, vsum, vl);
            c += (int)vl;
        }

        if (c < cols) {
            int center = srow[c];
            int right = center;
            int down = sdown[c];
            drow[c + cols] = center + right + down;
        }
    }

    return 0;
}
