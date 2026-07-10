/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4057
 * Dataset record id: teacher::codenet_9c40dfde3ab0ffe5_variant_b::grounded_direct_v1
 * sample_id: codenet_9c40dfde3ab0ffe5_variant_b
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
int neighborhood_block_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int r = 1;
    int written = 0;
    while (r < rows - 1) {
        int c = 1;
        while (c < cols - 1) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    sum += src[rr * src_stride + cc];
                    cc++;
                }
                rr++;
            }

            int x = sum < 0 ? -sum : sum;
            int y = src[r * src_stride + c];
            y = y < 0 ? -y : y;

            if (y == 0) {
                dst[r * dst_stride + c] = x;
            } else {
                while (y != 0) {
                    int t = y;
                    y = x % y;
                    x = t;
                }
                dst[r * dst_stride + c] = x;
            }

            written++;
            c++;
        }
        r++;
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_block_gcd(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    if (!src || !dst || rows < 3 || cols < 3 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    int written = 0;
    for (int r = 1; r < rows - 1; ++r) {
        const int *row0 = src + (r - 1) * src_stride;
        const int *row1 = src + r * src_stride;
        const int *row2 = src + (r + 1) * src_stride;
        int *drow = dst + r * dst_stride;

        int c = 1;
        int remaining = cols - 2;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vint32m1_t r0m1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c - 1), vl);
            vint32m1_t r00  = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t r0p1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c + 1), vl);

            vint32m1_t r1m1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c - 1), vl);
            vint32m1_t r10  = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t r1p1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c + 1), vl);

            vint32m1_t r2m1 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c - 1), vl);
            vint32m1_t r20  = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
            vint32m1_t r2p1 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c + 1), vl);

            vint32m1_t sum = __riscv_vadd_vv_i32m1(r0m1, r00, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r0p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r1m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r10, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r1p1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r2m1, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r20, vl);
            sum = __riscv_vadd_vv_i32m1(sum, r2p1, vl);

            vbool32_t m_sum_neg = __riscv_vmslt_vx_i32m1_b32(sum, 0, vl);
            vint32m1_t sum_abs = __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(sum, vl), sum, m_sum_neg, vl);

            vbool32_t m_center_neg = __riscv_vmslt_vx_i32m1_b32(r10, 0, vl);
            vint32m1_t center_abs =
                __riscv_vmerge_vvm_i32m1(__riscv_vneg_v_i32m1(r10, vl), r10, m_center_neg, vl);

            vint32m1_t x = sum_abs;
            vint32m1_t y = center_abs;

            vbool32_t m_y_nz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
            for (int iter = 0; iter < 64; ++iter) {
                vint32m1_t t = y;
                vint32m1_t r = __riscv_vrem_vv_i32m1_m(m_y_nz, x, y, vl);
                x = __riscv_vmerge_vvm_i32m1(t, x, m_y_nz, vl);
                y = __riscv_vmerge_vvm_i32m1(r, y, m_y_nz, vl);
                m_y_nz = __riscv_vmsne_vx_i32m1_b32(y, 0, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(drow + c), x, vl);

            c += (int)vl;
            remaining -= (int)vl;
            written += (int)vl;
        }
    }

    return written;
}
