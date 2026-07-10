/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4833
 * Dataset record id: teacher::codenet_bce53478718c1b17_variant_b::grounded_direct_v1
 * sample_id: codenet_bce53478718c1b17_variant_b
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
int matrix_block_stencil_carry(const unsigned int *src,
                               unsigned int *dst,
                               unsigned int *row_carry,
                               int rows,
                               int cols,
                               int block_cols,
                               unsigned int base)
{
    int r, bc, c;
    int nonzero_rows = 0;

    if (src == 0 || dst == 0 || row_carry == 0 || rows <= 0 || cols <= 0 || block_cols <= 0 || base < 2U) {
        return 0;
    }

    for (r = 0; r < rows; ++r) {
        unsigned long carry = 0UL;

        for (bc = 0; bc < cols; bc += block_cols) {
            int end_c = bc + block_cols;
            if (end_c > cols) {
                end_c = cols;
            }

            for (c = bc; c < end_c; ++c) {
                int idx = r * cols + c;
                unsigned long acc = (unsigned long)src[idx] * 4UL;

                if (r > 0) acc += (unsigned long)src[idx - cols];
                if (r + 1 < rows) acc += (unsigned long)src[idx + cols];
                if (c > 0) acc += (unsigned long)src[idx - 1];
                if (c + 1 < cols) acc += (unsigned long)src[idx + 1];

                acc += carry;
                dst[idx] = (unsigned int)(acc % base);
                carry = acc / base;
            }
        }

        row_carry[r] = (unsigned int)carry;
        if (carry != 0UL) {
            ++nonzero_rows;
        }
    }

    return nonzero_rows;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_block_stencil_carry(const unsigned int *src, unsigned int *dst, unsigned int *row_carry, int rows, int cols, int block_cols, unsigned int base)
{
    int nonzero_rows = 0;

    if (src == 0 || dst == 0 || row_carry == 0 || rows <= 0 || cols <= 0 || block_cols <= 0 || base < 2U) {
        return 0;
    }

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(uint32_t);
    const uint64_t base_u64 = (uint64_t)base;

    for (int r0 = 0; r0 < rows; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(rows - r0));

        __riscv_vsetvl_e64m2(vl);
        vuint64m2_t vcarry = __riscv_vmv_v_x_u64m2(0, vl);

        for (int bc = 0; bc < cols; bc += block_cols) {
            int end_c = bc + block_cols;
            if (end_c > cols) {
                end_c = cols;
            }

            for (int c = bc; c < end_c; ++c) {
                __riscv_vsetvl_e32m1(vl);

                const uint32_t *src_base = (const uint32_t *)(src + (size_t)r0 * (size_t)cols + (size_t)c);
                vuint32m1_t vsrc = __riscv_vlse32_v_u32m1(src_base, row_stride_bytes, vl);

                uint32_t up0 = 0;
                if (r0 > 0) {
                    up0 = src[(size_t)(r0 - 1) * (size_t)cols + (size_t)c];
                }
                uint32_t dn_last = 0;
                if ((size_t)r0 + vl < (size_t)rows) {
                    dn_last = src[((size_t)r0 + vl) * (size_t)cols + (size_t)c];
                }

                vuint32m1_t vup = __riscv_vslide1up_vx_u32m1(vsrc, up0, vl);
                vuint32m1_t vdn = __riscv_vslide1down_vx_u32m1(vsrc, dn_last, vl);

                vuint32m1_t vleft = __riscv_vmv_v_x_u32m1(0, vl);
                if (c > 0) {
                    const uint32_t *left_base =
                        (const uint32_t *)(src + (size_t)r0 * (size_t)cols + (size_t)(c - 1));
                    vleft = __riscv_vlse32_v_u32m1(left_base, row_stride_bytes, vl);
                }

                vuint32m1_t vright = __riscv_vmv_v_x_u32m1(0, vl);
                if (c + 1 < cols) {
                    const uint32_t *right_base =
                        (const uint32_t *)(src + (size_t)r0 * (size_t)cols + (size_t)(c + 1));
                    vright = __riscv_vlse32_v_u32m1(right_base, row_stride_bytes, vl);
                }

                vuint64m2_t vacc = __riscv_vwaddu_vx_u64m2(vsrc, 0, vl);
                vacc = __riscv_vsll_vx_u64m2(vacc, 2, vl);
                vacc = __riscv_vwaddu_wv_u64m2(vacc, vup, vl);
                vacc = __riscv_vwaddu_wv_u64m2(vacc, vdn, vl);
                vacc = __riscv_vwaddu_wv_u64m2(vacc, vleft, vl);
                vacc = __riscv_vwaddu_wv_u64m2(vacc, vright, vl);

                __riscv_vsetvl_e64m2(vl);
                vacc = __riscv_vadd_vv_u64m2(vacc, vcarry, vl);
                vuint64m2_t vrem = __riscv_vremu_vx_u64m2(vacc, base_u64, vl);
                vcarry = __riscv_vdivu_vx_u64m2(vacc, base_u64, vl);

                __riscv_vsetvl_e32m1(vl);
                vuint32m1_t vout = __riscv_vnsrl_wx_u32m1(vrem, 0, vl);
                uint32_t *dst_base = (uint32_t *)(dst + (size_t)r0 * (size_t)cols + (size_t)c);
                __riscv_vsse32_v_u32m1(dst_base, row_stride_bytes, vout, vl);
            }
        }

        __riscv_vsetvl_e32m1(vl);
        vuint32m1_t vcarry32 = __riscv_vnsrl_wx_u32m1(vcarry, 0, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(row_carry + r0), vcarry32, vl);

        vbool32_t carry_nz = __riscv_vmsne_vx_u32m1_b32(vcarry32, 0, vl);
        nonzero_rows += (int)__riscv_vcpop_m_b32(carry_nz, vl);

        r0 += (int)vl;
    }

    return nonzero_rows;
}
