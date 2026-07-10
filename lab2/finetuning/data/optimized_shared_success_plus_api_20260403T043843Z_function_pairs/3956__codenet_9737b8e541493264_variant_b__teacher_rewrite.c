/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3956
 * Dataset record id: teacher::codenet_9737b8e541493264_variant_b::grounded_direct_v1
 * sample_id: codenet_9737b8e541493264_variant_b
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
void smooth_matrix_u16(const unsigned short *in, unsigned short *out, int rows, int cols, int in_stride, int out_stride)
{
    int r, c;
    if (!in || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    c = 0;
    while (c < cols) {
        out[c] = in[c];
        c++;
    }

    r = 1;
    while (r < rows - 1) {
        int in_off = r * in_stride;
        int out_off = r * out_stride;

        out[out_off] = in[in_off];

        c = 1;
        while (c < cols - 1) {
            unsigned int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                int row_off = rr * in_stride;
                while (cc <= c + 1) {
                    sum += in[row_off + cc];
                    cc++;
                }
                rr++;
            }
            out[out_off + c] = (unsigned short)(sum / 9u);
            c++;
        }

        out[out_off + cols - 1] = in[in_off + cols - 1];
        r++;
    }

    if (rows > 1) {
        int last_in = (rows - 1) * in_stride;
        int last_out = (rows - 1) * out_stride;
        c = 0;
        while (c < cols) {
            out[last_out + c] = in[last_in + c];
            c++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void smooth_matrix_u16(const unsigned short *in, unsigned short *out, int rows, int cols, int in_stride, int out_stride)
{
    if (!in || !out || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols) {
        return;
    }

    int c = 0;
    while (c < cols) {
        size_t vl = __riscv_vsetvl_e16m1((size_t)(cols - c));
        vuint16m1_t v = __riscv_vle16_v_u16m1(in + c, vl);
        __riscv_vse16_v_u16m1(out + c, v, vl);
        c += (int)vl;
    }

    for (int r = 1; r < rows - 1; ++r) {
        const unsigned short *rowm1 = in + (ptrdiff_t)(r - 1) * in_stride;
        const unsigned short *row0 = in + (ptrdiff_t)r * in_stride;
        const unsigned short *rowp1 = in + (ptrdiff_t)(r + 1) * in_stride;
        unsigned short *out_row = out + (ptrdiff_t)r * out_stride;

        out_row[0] = row0[0];

        if (cols > 2) {
            int last = cols - 1;
            c = 1;
            while (c < last) {
                int remaining = last - c;
                size_t vl = __riscv_vsetvl_e16m1((size_t)remaining);

                vuint16m1_t a00 = __riscv_vle16_v_u16m1(rowm1 + (c - 1), vl);
                vuint16m1_t a01 = __riscv_vle16_v_u16m1(rowm1 + c, vl);
                vuint16m1_t a02 = __riscv_vle16_v_u16m1(rowm1 + (c + 1), vl);

                vuint16m1_t a10 = __riscv_vle16_v_u16m1(row0 + (c - 1), vl);
                vuint16m1_t a11 = __riscv_vle16_v_u16m1(row0 + c, vl);
                vuint16m1_t a12 = __riscv_vle16_v_u16m1(row0 + (c + 1), vl);

                vuint16m1_t a20 = __riscv_vle16_v_u16m1(rowp1 + (c - 1), vl);
                vuint16m1_t a21 = __riscv_vle16_v_u16m1(rowp1 + c, vl);
                vuint16m1_t a22 = __riscv_vle16_v_u16m1(rowp1 + (c + 1), vl);

                vuint32m2_t sum = __riscv_vwaddu_vx_u32m2(a00, 0, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a01, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a02, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a10, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a11, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a12, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a20, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a21, vl);
                sum = __riscv_vwaddu_wv_u32m2(sum, a22, vl);

                vuint32m2_t avg = __riscv_vdivu_vx_u32m2(sum, 9u, vl);
                vuint16m1_t outv = __riscv_vnsrl_wx_u16m1(avg, 0, vl);
                __riscv_vse16_v_u16m1(out_row + c, outv, vl);

                c += (int)vl;
            }
        }

        if (cols > 1) {
            out_row[cols - 1] = row0[cols - 1];
        }
    }

    if (rows > 1) {
        const unsigned short *in_last = in + (ptrdiff_t)(rows - 1) * in_stride;
        unsigned short *out_last = out + (ptrdiff_t)(rows - 1) * out_stride;
        c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e16m1((size_t)(cols - c));
            vuint16m1_t v = __riscv_vle16_v_u16m1(in_last + c, vl);
            __riscv_vse16_v_u16m1(out_last + c, v, vl);
            c += (int)vl;
        }
    }
}
