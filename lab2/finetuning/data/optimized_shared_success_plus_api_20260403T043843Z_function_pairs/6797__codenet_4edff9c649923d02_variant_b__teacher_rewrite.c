/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6797
 * Dataset record id: teacher::codenet_4edff9c649923d02_variant_b::grounded_direct_v1
 * sample_id: codenet_4edff9c649923d02_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void block_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride) {
    int r = 0;
    while (r + 1 < rows) {
        int c = 0;
        while (c + 1 < cols) {
            int p00 = src[r * stride + c];
            int p01 = src[r * stride + c + 1];
            int p10 = src[(r + 1) * stride + c];
            int p11 = src[(r + 1) * stride + c + 1];

            int row_diff = (p00 + p01) - (p10 + p11);
            int col_diff = (p00 + p10) - (p01 + p11);

            int pair[2];
            pair[0] = row_diff < 0 ? -row_diff : row_diff;
            pair[1] = col_diff < 0 ? -col_diff : col_diff;

            int g;
            if (pair[0] == 0 && pair[1] == 0) {
                g = 0;
            } else if (pair[0] == 0) {
                g = pair[1];
            } else if (pair[1] == 0) {
                g = pair[0];
            } else {
                while (pair[1] != 0) {
                    int rem = pair[0] % pair[1];
                    pair[0] = pair[1];
                    pair[1] = rem;
                }
                g = pair[0];
            }

            dst[r * stride + c] = g;
            dst[r * stride + c + 1] = g;
            dst[(r + 1) * stride + c] = g;
            dst[(r + 1) * stride + c + 1] = g;

            c += 2;
        }

        if (cols % 2 != 0) {
            dst[r * stride + (cols - 1)] = src[r * stride + (cols - 1)];
            dst[(r + 1) * stride + (cols - 1)] = src[(r + 1) * stride + (cols - 1)];
        }

        r += 2;
    }

    if (rows % 2 != 0) {
        int c = 0;
        while (c < cols) {
            dst[(rows - 1) * stride + c] = src[(rows - 1) * stride + c];
            c++;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighbor_gcd(const int *src, int *dst, int rows, int cols, int stride)
{
    int r = 0;
    while (r + 1 < rows) {
        const int *row0 = src + r * stride;
        const int *row1 = src + (r + 1) * stride;
        int *out0 = dst + r * stride;
        int *out1 = dst + (r + 1) * stride;

        int block_count = cols / 2;
        int i = 0;
        ptrdiff_t pair_byte_stride = (ptrdiff_t)(2 * (int)sizeof(int));

        while (i < block_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(block_count - i));

            const int32_t *base00 = (const int32_t *)(row0 + 2 * i);
            const int32_t *base01 = (const int32_t *)(row0 + 2 * i + 1);
            const int32_t *base10 = (const int32_t *)(row1 + 2 * i);
            const int32_t *base11 = (const int32_t *)(row1 + 2 * i + 1);

            vint32m1_t vp00 = __riscv_vlse32_v_i32m1(base00, pair_byte_stride, vl);
            vint32m1_t vp01 = __riscv_vlse32_v_i32m1(base01, pair_byte_stride, vl);
            vint32m1_t vp10 = __riscv_vlse32_v_i32m1(base10, pair_byte_stride, vl);
            vint32m1_t vp11 = __riscv_vlse32_v_i32m1(base11, pair_byte_stride, vl);

            vint32m1_t vrow_top = __riscv_vadd_vv_i32m1(vp00, vp01, vl);
            vint32m1_t vrow_bot = __riscv_vadd_vv_i32m1(vp10, vp11, vl);
            vint32m1_t vcol_left = __riscv_vadd_vv_i32m1(vp00, vp10, vl);
            vint32m1_t vcol_right = __riscv_vadd_vv_i32m1(vp01, vp11, vl);

            vint32m1_t vrow_diff = __riscv_vsub_vv_i32m1(vrow_top, vrow_bot, vl);
            vint32m1_t vcol_diff = __riscv_vsub_vv_i32m1(vcol_left, vcol_right, vl);

            vbool32_t mrow_neg = __riscv_vmslt_vx_i32m1_b32(vrow_diff, 0, vl);
            vbool32_t mcol_neg = __riscv_vmslt_vx_i32m1_b32(vcol_diff, 0, vl);
            vint32m1_t vrow_neg = __riscv_vneg_v_i32m1(vrow_diff, vl);
            vint32m1_t vcol_neg = __riscv_vneg_v_i32m1(vcol_diff, vl);

            vint32m1_t va = __riscv_vmerge_vvm_i32m1(vrow_diff, vrow_neg, mrow_neg, vl);
            vint32m1_t vb = __riscv_vmerge_vvm_i32m1(vcol_diff, vcol_neg, mcol_neg, vl);

            vbool32_t mask = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            while (__riscv_vcpop_m_b32(mask, vl) != 0) {
                vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(mask, va, vb, vl);
                vint32m1_t va_next = __riscv_vmerge_vvm_i32m1(va, vb, mask, vl);
                vint32m1_t vb_next = __riscv_vmerge_vvm_i32m1(vb, vrem, mask, vl);
                va = va_next;
                vb = vb_next;
                mask = __riscv_vmsne_vx_i32m1_b32(vb, 0, vl);
            }

            vint32m1_t vg = va;

            int32_t *out00 = (int32_t *)(out0 + 2 * i);
            int32_t *out01 = (int32_t *)(out0 + 2 * i + 1);
            int32_t *out10 = (int32_t *)(out1 + 2 * i);
            int32_t *out11 = (int32_t *)(out1 + 2 * i + 1);

            __riscv_vsse32_v_i32m1(out00, pair_byte_stride, vg, vl);
            __riscv_vsse32_v_i32m1(out01, pair_byte_stride, vg, vl);
            __riscv_vsse32_v_i32m1(out10, pair_byte_stride, vg, vl);
            __riscv_vsse32_v_i32m1(out11, pair_byte_stride, vg, vl);

            i += (int)vl;
        }

        if ((cols & 1) != 0) {
            int last = cols - 1;
            out0[last] = row0[last];
            out1[last] = row1[last];
        }

        r += 2;
    }

    if ((rows & 1) != 0) {
        int last_row = rows - 1;
        const int *src_last = src + last_row * stride;
        int *dst_last = dst + last_row * stride;
        int c = 0;
        while (c < cols) {
            dst_last[c] = src_last[c];
            c++;
        }
    }
}
