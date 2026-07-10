/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4060
 * Dataset record id: teacher::codenet_9c4c70581699fa89_variant_b::grounded_direct_v1
 * sample_id: codenet_9c4c70581699fa89_variant_b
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
void sieve_style_matrix_accumulate(const int *src, int rows, int cols, int src_stride,
                                   int *mask, int mask_stride,
                                   int *dst, int dst_stride) {
    if (!src || !mask || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *mrow = mask + r * mask_stride;
        int *drow = dst + r * dst_stride;
        for (int c = 0; c < cols; ++c) {
            mrow[c] = 1;
            drow[c] = 0;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int k = 2; k < limit; ++k) {
        if (src[k * src_stride + k] != 0 && mask[k * mask_stride + k]) {
            for (int r = k * 2; r < rows; r += k) {
                mask[r * mask_stride + k] = 0;
            }
            for (int c = k * 2; c < cols; c += k) {
                mask[k * mask_stride + c] = 0;
            }
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            int sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                const int *srow = src + (r + dr) * src_stride;
                const int *mrow = mask + (r + dr) * mask_stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    sum += srow[cc] * mrow[cc];
                }
            }
            dst[r * dst_stride + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_style_matrix_accumulate(const int *src, int rows, int cols, int src_stride, int *mask, int mask_stride, int *dst, int dst_stride)
{
    if (!src || !mask || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int *mrow = mask + r * mask_stride;
        int *drow = dst + r * dst_stride;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(mrow + c), vone, vl);
            __riscv_vse32_v_i32m1((int32_t *)(drow + c), vzero, vl);
            c += (int)vl;
        }
    }

    int limit = rows < cols ? rows : cols;
    for (int k = 2; k < limit; ++k) {
        if (src[k * src_stride + k] != 0 && mask[k * mask_stride + k]) {
            for (int r = k * 2; r < rows; r += k) {
                mask[r * mask_stride + k] = 0;
            }
            for (int c = k * 2; c < cols; c += k) {
                mask[k * mask_stride + c] = 0;
            }
        }
    }

    if (rows < 3 || cols < 3) {
        return;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const int *srow0 = src + (r - 1) * src_stride;
        const int *srow1 = src + r * src_stride;
        const int *srow2 = src + (r + 1) * src_stride;
        const int *mrow0 = mask + (r - 1) * mask_stride;
        const int *mrow1 = mask + r * mask_stride;
        const int *mrow2 = mask + (r + 1) * mask_stride;
        int *drow = dst + r * dst_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t s0m1 = __riscv_vle32_v_i32m1((const int32_t *)(srow0 + c - 1), vl);
            vint32m1_t s00 = __riscv_vle32_v_i32m1((const int32_t *)(srow0 + c), vl);
            vint32m1_t s0p1 = __riscv_vle32_v_i32m1((const int32_t *)(srow0 + c + 1), vl);
            vint32m1_t m0m1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow0 + c - 1), vl);
            vint32m1_t m00 = __riscv_vle32_v_i32m1((const int32_t *)(mrow0 + c), vl);
            vint32m1_t m0p1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow0 + c + 1), vl);

            vint32m1_t s1m1 = __riscv_vle32_v_i32m1((const int32_t *)(srow1 + c - 1), vl);
            vint32m1_t s10 = __riscv_vle32_v_i32m1((const int32_t *)(srow1 + c), vl);
            vint32m1_t s1p1 = __riscv_vle32_v_i32m1((const int32_t *)(srow1 + c + 1), vl);
            vint32m1_t m1m1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow1 + c - 1), vl);
            vint32m1_t m10 = __riscv_vle32_v_i32m1((const int32_t *)(mrow1 + c), vl);
            vint32m1_t m1p1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow1 + c + 1), vl);

            vint32m1_t s2m1 = __riscv_vle32_v_i32m1((const int32_t *)(srow2 + c - 1), vl);
            vint32m1_t s20 = __riscv_vle32_v_i32m1((const int32_t *)(srow2 + c), vl);
            vint32m1_t s2p1 = __riscv_vle32_v_i32m1((const int32_t *)(srow2 + c + 1), vl);
            vint32m1_t m2m1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow2 + c - 1), vl);
            vint32m1_t m20 = __riscv_vle32_v_i32m1((const int32_t *)(mrow2 + c), vl);
            vint32m1_t m2p1 = __riscv_vle32_v_i32m1((const int32_t *)(mrow2 + c + 1), vl);

            vint32m1_t sum = __riscv_vmul_vv_i32m1(s0m1, m0m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s00, m00, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s0p1, m0p1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s1m1, m1m1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s10, m10, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s1p1, m1p1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s2m1, m2m1, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s20, m20, vl), vl);
            sum = __riscv_vadd_vv_i32m1(sum, __riscv_vmul_vv_i32m1(s2p1, m2p1, vl), vl);

            __riscv_vse32_v_i32m1((int32_t *)(drow + c), sum, vl);
            c += (int)vl;
        }
    }
}
