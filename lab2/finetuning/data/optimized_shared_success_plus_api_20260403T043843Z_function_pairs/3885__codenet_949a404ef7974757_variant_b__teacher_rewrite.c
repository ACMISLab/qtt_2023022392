/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3885
 * Dataset record id: teacher::codenet_949a404ef7974757_variant_b::grounded_direct_v1
 * sample_id: codenet_949a404ef7974757_variant_b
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
void neighborhood_crc32_scalar(const unsigned char *src, int rows, int cols, int src_stride,
                               unsigned int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            unsigned int sum = 0;
            for (int rr = r0; rr <= r1; ++rr) {
                const unsigned char *row_ptr = src + rr * src_stride;
                for (int cc = c0; cc <= c1; ++cc) {
                    sum += (unsigned int)row_ptr[cc];
                }
            }

            unsigned int state = sum ^ ((unsigned int)(r + 1) * 0x9E3779B1u) ^ ((unsigned int)(c + 1) * 0x85EBCA6Bu);
            for (int bit = 0; bit < 8; ++bit) {
                state = (state >> 1) ^ (0x82F63B78u & (0u - (state & 1u)));
            }

            dst[r * dst_stride + c] = state;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_crc32_scalar(const unsigned char *src, int rows, int cols, int src_stride, unsigned int *dst, int dst_stride)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        int row_count = r1 - r0 + 1;

        const unsigned char *rp0 = src + r0 * src_stride;
        const unsigned char *rp1 = (row_count >= 2) ? (src + (r0 + 1) * src_stride) : rp0;
        const unsigned char *rp2 = (row_count == 3) ? (src + (r0 + 2) * src_stride) : rp1;

        int32_t rowbuf0[cols];
        int32_t rowbuf1[cols];
        int32_t rowbuf2[cols];
        int32_t sum_row[cols];

        for (int c = 0; c < cols; ++c) {
            rowbuf0[c] = (int32_t)rp0[c];
            if (row_count >= 2) rowbuf1[c] = (int32_t)rp1[c];
            if (row_count == 3) rowbuf2[c] = (int32_t)rp2[c];
        }

        if (cols == 1) {
            int32_t s = rowbuf0[0];
            if (row_count >= 2) s += rowbuf1[0];
            if (row_count == 3) s += rowbuf2[0];
            sum_row[0] = s;
        } else {
            int32_t left_sum = rowbuf0[0] + rowbuf0[1];
            if (row_count >= 2) left_sum += rowbuf1[0] + rowbuf1[1];
            if (row_count == 3) left_sum += rowbuf2[0] + rowbuf2[1];
            sum_row[0] = left_sum;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t a_l = __riscv_vle32_v_i32m1(&rowbuf0[c - 1], vl);
                vint32m1_t a_m = __riscv_vle32_v_i32m1(&rowbuf0[c], vl);
                vint32m1_t a_r = __riscv_vle32_v_i32m1(&rowbuf0[c + 1], vl);
                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(a_l, a_m, vl), a_r, vl);

                if (row_count >= 2) {
                    vint32m1_t b_l = __riscv_vle32_v_i32m1(&rowbuf1[c - 1], vl);
                    vint32m1_t b_m = __riscv_vle32_v_i32m1(&rowbuf1[c], vl);
                    vint32m1_t b_r = __riscv_vle32_v_i32m1(&rowbuf1[c + 1], vl);
                    vint32m1_t b_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(b_l, b_m, vl), b_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, b_sum, vl);
                }
                if (row_count == 3) {
                    vint32m1_t d_l = __riscv_vle32_v_i32m1(&rowbuf2[c - 1], vl);
                    vint32m1_t d_m = __riscv_vle32_v_i32m1(&rowbuf2[c], vl);
                    vint32m1_t d_r = __riscv_vle32_v_i32m1(&rowbuf2[c + 1], vl);
                    vint32m1_t d_sum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(d_l, d_m, vl), d_r, vl);
                    v_sum = __riscv_vadd_vv_i32m1(v_sum, d_sum, vl);
                }

                __riscv_vse32_v_i32m1(&sum_row[c], v_sum, vl);
                c += (int)vl;
            }

            int32_t right_sum = rowbuf0[cols - 2] + rowbuf0[cols - 1];
            if (row_count >= 2) right_sum += rowbuf1[cols - 2] + rowbuf1[cols - 1];
            if (row_count == 3) right_sum += rowbuf2[cols - 2] + rowbuf2[cols - 1];
            sum_row[cols - 1] = right_sum;
        }

        unsigned int row_mix = (unsigned int)(r + 1) * 0x9E3779B1u;
        unsigned int *dp = dst + r * dst_stride;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

            vuint32m1_t vsum = __riscv_vle32_v_u32m1((const uint32_t *)&sum_row[c], vl);

            vuint32m1_t vcol = __riscv_vid_v_u32m1(vl);
            vcol = __riscv_vadd_vx_u32m1(vcol, (uint32_t)(c + 1), vl);
            vuint32m1_t vmix_col = __riscv_vmul_vx_u32m1(vcol, 0x85EBCA6Bu, vl);

            vuint32m1_t vstate = __riscv_vxor_vv_u32m1(vsum, __riscv_vmv_v_x_u32m1(row_mix, vl), vl);
            vstate = __riscv_vxor_vv_u32m1(vstate, vmix_col, vl);

            for (int bit = 0; bit < 8; ++bit) {
                vuint32m1_t lsb = __riscv_vand_vx_u32m1(vstate, 1u, vl);
                vuint32m1_t m = __riscv_vrsub_vx_u32m1(lsb, 0u, vl);
                vuint32m1_t poly = __riscv_vand_vx_u32m1(m, 0x82F63B78u, vl);
                vstate = __riscv_vxor_vv_u32m1(__riscv_vsrl_vx_u32m1(vstate, 1, vl), poly, vl);
            }

            __riscv_vse32_v_u32m1((uint32_t *)(dp + c), vstate, vl);
            c += (int)vl;
        }
    }
}
