/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7295
 * Dataset record id: teacher::codenet_9f315124e238ac99_variant_b::grounded_direct_v1
 * sample_id: codenet_9f315124e238ac99_variant_b
 * split: test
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
int box_blur_u16(const unsigned short *src, unsigned short *dst, int rows, int cols)
{
    int r, c, dr, dc;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                dst[r * cols + c] = src[r * cols + c];
            }
        }
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        dst[r * cols] = src[r * cols];
        dst[r * cols + (cols - 1)] = src[r * cols + (cols - 1)];
    }

    for (c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (r = 1; r < rows - 1; ++r) {
        for (c = 1; c < cols - 1; ++c) {
            unsigned int sum = 0;
            for (dr = -1; dr <= 1; ++dr) {
                const unsigned short *row_ptr = src + (r + dr) * cols + (c - 1);
                for (dc = 0; dc < 3; ++dc) {
                    sum += row_ptr[dc];
                }
            }
            dst[r * cols + c] = (unsigned short)(sum / 9U);
        }
    }

    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int box_blur_u16(const unsigned short *src, unsigned short *dst, int rows, int cols)
{
    int r, c;
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }

    if (rows < 3 || cols < 3) {
        for (r = 0; r < rows; ++r) {
            for (c = 0; c < cols; ++c) {
                dst[r * cols + c] = src[r * cols + c];
            }
        }
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        dst[r * cols] = src[r * cols];
        dst[r * cols + (cols - 1)] = src[r * cols + (cols - 1)];
    }

    for (c = 0; c < cols; ++c) {
        dst[c] = src[c];
        dst[(rows - 1) * cols + c] = src[(rows - 1) * cols + c];
    }

    for (r = 1; r < rows - 1; ++r) {
        const uint16_t *row0 = (const uint16_t *)src + (size_t)(r - 1) * (size_t)cols;
        const uint16_t *row1 = row0 + (size_t)cols;
        const uint16_t *row2 = row1 + (size_t)cols;
        uint16_t *drow = (uint16_t *)dst + (size_t)r * (size_t)cols;

        c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)remaining);

            vuint16m1_t t0l = __riscv_vle16_v_u16m1(row0 + c - 1, vl);
            vuint16m1_t t0m = __riscv_vle16_v_u16m1(row0 + c, vl);
            vuint16m1_t t0r = __riscv_vle16_v_u16m1(row0 + c + 1, vl);
            vuint16m1_t t1l = __riscv_vle16_v_u16m1(row1 + c - 1, vl);
            vuint16m1_t t1m = __riscv_vle16_v_u16m1(row1 + c, vl);
            vuint16m1_t t1r = __riscv_vle16_v_u16m1(row1 + c + 1, vl);
            vuint16m1_t t2l = __riscv_vle16_v_u16m1(row2 + c - 1, vl);
            vuint16m1_t t2m = __riscv_vle16_v_u16m1(row2 + c, vl);
            vuint16m1_t t2r = __riscv_vle16_v_u16m1(row2 + c + 1, vl);

            vuint32m2_t sum = __riscv_vwaddu_vx_u32m2(t0l, 0, vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t0m, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t0r, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t1l, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t1m, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t1r, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t2l, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t2m, 0, vl), vl);
            sum = __riscv_vadd_vv_u32m2(sum, __riscv_vwaddu_vx_u32m2(t2r, 0, vl), vl);

            vuint32m2_t avg = __riscv_vdivu_vx_u32m2(sum, 9, vl);
            vuint16m1_t out = __riscv_vnsrl_wx_u16m1(avg, 0, vl);
            __riscv_vse16_v_u16m1(drow + c, out, vl);

            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    return 0;
}
