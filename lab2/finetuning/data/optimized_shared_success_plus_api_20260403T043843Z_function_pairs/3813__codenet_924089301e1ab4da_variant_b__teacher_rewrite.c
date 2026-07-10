/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3813
 * Dataset record id: teacher::codenet_924089301e1ab4da_variant_b::grounded_direct_v1
 * sample_id: codenet_924089301e1ab4da_variant_b
 * split: train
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
void fission_matrix_neighborhood_mix(
    const unsigned int *input,
    int rows,
    int cols,
    int in_stride,
    int lsb_to_fill,
    unsigned long long *output,
    int out_stride)
{
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols || lsb_to_fill < 0) {
        return;
    }

    unsigned int mask_seed = 0x7fffffffu;
    int bits_filled_per_iter = 0;
    while (mask_seed != 0u) {
        bits_filled_per_iter += (int)(mask_seed & 1u);
        mask_seed >>= 1;
    }
    if (bits_filled_per_iter <= 0) {
        bits_filled_per_iter = 1;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            unsigned long long bit_mixed = 0ull;
            unsigned long long center = (unsigned long long)input[r * in_stride + c];

            for (int lsb = 0; lsb <= lsb_to_fill; lsb += bits_filled_per_iter) {
                unsigned long long lane = center
                    + (unsigned long long)(r + 1) * 1315423911ull
                    + (unsigned long long)(c + 3) * 2654435761ull
                    + (unsigned long long)(lsb + 7) * 40503ull;
                int shift = lsb % 63;
                bit_mixed ^= (lane << shift) ^ (lane >> (63 - shift));
            }

            unsigned long long neighborhood_sum = 0ull;
            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                int base = rr * in_stride;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    neighborhood_sum += (unsigned long long)input[base + cc];
                }
            }

            output[r * out_stride + c] = (bit_mixed & 0x7fffffffffffffffull) + neighborhood_sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

void fission_matrix_neighborhood_mix(const unsigned int *input,
                                     int rows,
                                     int cols,
                                     int in_stride,
                                     int lsb_to_fill,
                                     unsigned long long *output,
                                     int out_stride)
{
    if (!input || !output || rows <= 0 || cols <= 0 || in_stride < cols || out_stride < cols ||
        lsb_to_fill < 0) {
        return;
    }

    unsigned int mask_seed = 0x7fffffffu;
    int bits_filled_per_iter = 0;
    while (mask_seed != 0u) {
        bits_filled_per_iter += (int)(mask_seed & 1u);
        mask_seed >>= 1;
    }
    if (bits_filled_per_iter <= 0) {
        bits_filled_per_iter = 1;
    }

    const uint64_t mix_mask = 0x7fffffffffffffffull;

    for (int r = 0; r < rows; ++r) {
        const int r_begin = (r > 0) ? (r - 1) : r;
        const int r_end = (r + 1 < rows) ? (r + 1) : r;

        const unsigned int *row_r = input + (ptrdiff_t)r * (ptrdiff_t)in_stride;
        unsigned long long *out_r = output + (ptrdiff_t)r * (ptrdiff_t)out_stride;

        const uint64_t r_term = (uint64_t)(r + 1) * 1315423911ull;

        for (int c = 0; c < cols;) {
            size_t vl = __riscv_vsetvl_e64m2((size_t)(cols - c));

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)c, vl);

            vbool32_t has_left = __riscv_vmsne_vx_u32m1_b32(vcol32, 0, vl);
            vbool32_t has_right =
                __riscv_vmsltu_vx_u32m1_b32(vcol32, (uint32_t)(cols - 1), vl);

            vuint32m1_t vcenter32 = __riscv_vle32_v_u32m1(row_r + c, vl);
            vuint64m2_t vcenter = __riscv_vzext_vf2_u64m2(vcenter32, vl);

            vuint64m2_t vcol64 = __riscv_vzext_vf2_u64m2(vcol32, vl);
            vuint64m2_t vcol_term = __riscv_vmul_vx_u64m2(
                __riscv_vadd_vx_u64m2(vcol64, 3, vl), 2654435761ull, vl);

            vuint64m2_t vbase = __riscv_vadd_vv_u64m2(vcenter, vcol_term, vl);
            vbase = __riscv_vadd_vx_u64m2(vbase, r_term, vl);

            vuint64m2_t vmix = __riscv_vmv_v_x_u64m2(0, vl);
            for (int lsb = 0; lsb <= lsb_to_fill; lsb += bits_filled_per_iter) {
                const uint64_t lsb_term = (uint64_t)(lsb + 7) * 40503ull;
                vuint64m2_t vlane = __riscv_vadd_vx_u64m2(vbase, lsb_term, vl);

                const unsigned int sh = (unsigned int)(lsb % 63);
                const unsigned int rsh = 63u - sh;

                vuint64m2_t vls = __riscv_vsll_vx_u64m2(vlane, sh, vl);
                vuint64m2_t vrs = __riscv_vsrl_vx_u64m2(vlane, rsh, vl);
                vuint64m2_t vrot = __riscv_vxor_vv_u64m2(vls, vrs, vl);
                vmix = __riscv_vxor_vv_u64m2(vmix, vrot, vl);
            }
            vmix = __riscv_vand_vx_u64m2(vmix, mix_mask, vl);

            vuint64m2_t vneigh = __riscv_vmv_v_x_u64m2(0, vl);
            vuint64m2_t vzero = __riscv_vmv_v_x_u64m2(0, vl);

            for (int rr = r_begin; rr <= r_end; ++rr) {
                const unsigned int *row_rr = input + (ptrdiff_t)rr * (ptrdiff_t)in_stride;

                const uint32_t left_scalar = (c > 0) ? row_rr[c - 1] : 0u;
                const uint32_t right_scalar = (c + (int)vl < cols) ? row_rr[c + (int)vl] : 0u;

                vuint32m1_t vmid32 = __riscv_vle32_v_u32m1(row_rr + c, vl);
                vuint32m1_t vleft32 = __riscv_vslide1up_vx_u32m1(vmid32, left_scalar, vl);
                vuint32m1_t vright32 = __riscv_vslide1down_vx_u32m1(vmid32, right_scalar, vl);

                vuint64m2_t vmid = __riscv_vzext_vf2_u64m2(vmid32, vl);
                vuint64m2_t vleft = __riscv_vzext_vf2_u64m2(vleft32, vl);
                vuint64m2_t vright = __riscv_vzext_vf2_u64m2(vright32, vl);

                vleft = __riscv_vmerge_vvm_u64m2(vzero, vleft, has_left, vl);
                vright = __riscv_vmerge_vvm_u64m2(vzero, vright, has_right, vl);

                vuint64m2_t vsum = __riscv_vadd_vv_u64m2(vmid, vleft, vl);
                vsum = __riscv_vadd_vv_u64m2(vsum, vright, vl);
                vneigh = __riscv_vadd_vv_u64m2(vneigh, vsum, vl);
            }

            vuint64m2_t vout = __riscv_vadd_vv_u64m2(vmix, vneigh, vl);
            __riscv_vse64_v_u64m2((uint64_t *)(out_r + c), vout, vl);

            c += (int)vl;
        }
    }
}
