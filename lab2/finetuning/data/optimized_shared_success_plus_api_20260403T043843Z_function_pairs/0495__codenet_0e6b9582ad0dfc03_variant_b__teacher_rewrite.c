/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0495
 * Dataset record id: teacher::codenet_0e6b9582ad0dfc03_variant_b::grounded_direct_v1
 * sample_id: codenet_0e6b9582ad0dfc03_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
 * profile_bucket: vec1d_int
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
int build_digit_cross_sums(const char *a, int nrows, int ncols, int row_stride, int *out) {
    if (!a || !out || nrows <= 0 || ncols <= 0 || row_stride < ncols) {
        return -1;
    }

    int invalid_count = 0;
    for (int i = 0; i < nrows; ++i) {
        for (int j = 0; j < ncols; ++j) {
            int src_idx = i * row_stride + j;
            char c = a[src_idx];

            if (c < '0' || c > '9') {
                out[i * ncols + j] = -1;
                invalid_count++;
                continue;
            }

            int sum = c - '0';

            if (i > 0) {
                char up = a[(i - 1) * row_stride + j];
                if (up >= '0' && up <= '9') {
                    sum += up - '0';
                }
            }
            if (i + 1 < nrows) {
                char down = a[(i + 1) * row_stride + j];
                if (down >= '0' && down <= '9') {
                    sum += down - '0';
                }
            }
            if (j > 0) {
                char left = a[i * row_stride + (j - 1)];
                if (left >= '0' && left <= '9') {
                    sum += left - '0';
                }
            }
            if (j + 1 < ncols) {
                char right = a[i * row_stride + (j + 1)];
                if (right >= '0' && right <= '9') {
                    sum += right - '0';
                }
            }

            out[i * ncols + j] = sum;
        }
    }

    return invalid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_digit_cross_sums(const char *a, int nrows, int ncols, int row_stride, int *out)
{
    if (!a || !out || nrows <= 0 || ncols <= 0 || row_stride < ncols) {
        return -1;
    }

    int invalid_count = 0;

    for (int i = 0; i < nrows; ++i) {
        const uint8_t *row = (const uint8_t *)a + (ptrdiff_t)i * (ptrdiff_t)row_stride;
        const uint8_t *up_row = (i > 0) ? ((const uint8_t *)a + (ptrdiff_t)(i - 1) * (ptrdiff_t)row_stride) : (const uint8_t *)0;
        const uint8_t *down_row =
            (i + 1 < nrows) ? ((const uint8_t *)a + (ptrdiff_t)(i + 1) * (ptrdiff_t)row_stride) : (const uint8_t *)0;
        int *out_row = out + i * ncols;

        int j = 0;
        while (j < ncols) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)(ncols - j));

            vuint8m1_t vcenter_b = __riscv_vle8_v_u8m1(row + j, vl);

            uint8_t prev_b = (j > 0) ? row[j - 1] : (uint8_t)0;
            int j_next = j + (int)vl;
            uint8_t next_b = (j_next < ncols) ? row[j_next] : (uint8_t)0;

            vuint8m1_t vleft_b = __riscv_vslide1down_vx_u8m1(vcenter_b, prev_b, vl);
            vuint8m1_t vright_b = __riscv_vslide1up_vx_u8m1(vcenter_b, next_b, vl);

            vuint8m1_t vup_b = up_row ? __riscv_vle8_v_u8m1(up_row + j, vl) : __riscv_vmv_v_x_u8m1(0, vl);
            vuint8m1_t vdown_b = down_row ? __riscv_vle8_v_u8m1(down_row + j, vl) : __riscv_vmv_v_x_u8m1(0, vl);

            vbool8_t mcenter_ge0 = __riscv_vmsgeu_vx_u8m1_b8(vcenter_b, (uint8_t)'0', vl);
            vbool8_t mcenter_le9 = __riscv_vmsleu_vx_u8m1_b8(vcenter_b, (uint8_t)'9', vl);
            vbool8_t mcenter = __riscv_vmand_mm_b8(mcenter_ge0, mcenter_le9, vl);

            size_t valid = __riscv_vcpop_m_b8(mcenter, vl);
            invalid_count += (int)((size_t)vl - valid);

            vuint8m1_t vcenter_v = __riscv_vsub_vx_u8m1(vcenter_b, (uint8_t)'0', vl);
            vcenter_v = __riscv_vmerge_vxm_u8m1(vcenter_v, 0, mcenter, vl);

            vbool8_t mup = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(vup_b, (uint8_t)'0', vl),
                                               __riscv_vmsleu_vx_u8m1_b8(vup_b, (uint8_t)'9', vl), vl);
            vuint8m1_t vup_v = __riscv_vsub_vx_u8m1(vup_b, (uint8_t)'0', vl);
            vup_v = __riscv_vmerge_vxm_u8m1(vup_v, 0, mup, vl);

            vbool8_t mdown = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(vdown_b, (uint8_t)'0', vl),
                                                 __riscv_vmsleu_vx_u8m1_b8(vdown_b, (uint8_t)'9', vl), vl);
            vuint8m1_t vdown_v = __riscv_vsub_vx_u8m1(vdown_b, (uint8_t)'0', vl);
            vdown_v = __riscv_vmerge_vxm_u8m1(vdown_v, 0, mdown, vl);

            vbool8_t mleft = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(vleft_b, (uint8_t)'0', vl),
                                                 __riscv_vmsleu_vx_u8m1_b8(vleft_b, (uint8_t)'9', vl), vl);
            vuint8m1_t vleft_v = __riscv_vsub_vx_u8m1(vleft_b, (uint8_t)'0', vl);
            vleft_v = __riscv_vmerge_vxm_u8m1(vleft_v, 0, mleft, vl);

            vbool8_t mright = __riscv_vmand_mm_b8(__riscv_vmsgeu_vx_u8m1_b8(vright_b, (uint8_t)'0', vl),
                                                  __riscv_vmsleu_vx_u8m1_b8(vright_b, (uint8_t)'9', vl), vl);
            vuint8m1_t vright_v = __riscv_vsub_vx_u8m1(vright_b, (uint8_t)'0', vl);
            vright_v = __riscv_vmerge_vxm_u8m1(vright_v, 0, mright, vl);

            vuint8m1_t vsum8 = __riscv_vadd_vv_u8m1(vcenter_v, vup_v, vl);
            vsum8 = __riscv_vadd_vv_u8m1(vsum8, vdown_v, vl);
            vsum8 = __riscv_vadd_vv_u8m1(vsum8, vleft_v, vl);
            vsum8 = __riscv_vadd_vv_u8m1(vsum8, vright_v, vl);

            size_t vl32 = __riscv_vsetvl_e32m4((size_t)(ncols - j));
            vuint32m4_t vsum32 = __riscv_vzext_vf4_u32m4(vsum8, vl32);
            vuint32m4_t vout32 = __riscv_vmerge_vxm_u32m4(vsum32, 0xFFFFFFFFu, mcenter, vl32);

            __riscv_vse32_v_u32m4((uint32_t *)(out_row + j), vout32, vl32);
            j += (int)vl;
        }
    }

    return invalid_count;
}
