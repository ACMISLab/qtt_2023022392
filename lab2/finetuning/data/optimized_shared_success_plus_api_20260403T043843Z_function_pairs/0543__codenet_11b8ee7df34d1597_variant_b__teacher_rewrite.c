/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0543
 * Dataset record id: teacher::codenet_11b8ee7df34d1597_variant_b::grounded_direct_v1
 * sample_id: codenet_11b8ee7df34d1597_variant_b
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
int matrix_neighbor_digit_mix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride) {
    int r = 0;
    int checksum = 0;

    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int out_val;
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                out_val = src[r * src_stride + c];
            } else {
                int neighbor_sum = 0;
                int dr = -1;
                while (dr <= 1) {
                    int dc = -1;
                    while (dc <= 1) {
                        if (dr != 0 || dc != 0) {
                            neighbor_sum += src[(r + dr) * src_stride + (c + dc)];
                        }
                        dc++;
                    }
                    dr++;
                }

                int center = src[r * src_stride + c];
                unsigned int mag = center < 0 ? (unsigned int)(-(long long)center) : (unsigned int)center;
                int digits = 1;
                while (mag >= 10U) {
                    mag /= 10U;
                    digits++;
                }

                out_val = neighbor_sum + digits * center;
            }

            dst[r * dst_stride + c] = out_val;
            checksum ^= (out_val + (r * 131 + c * 17));
            c++;
        }
        r++;
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int matrix_neighbor_digit_mix(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    int r = 0;
    int checksum = 0;

    while (r < rows) {
        const int *src_row = src + r * src_stride;
        int *dst_row = dst + r * dst_stride;
        int row_bias = r * 131;

        if (r == 0 || r == rows - 1) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v_out = __riscv_vle32_v_i32m1(src_row + c, vl);
                __riscv_vse32_v_i32m1(dst_row + c, v_out, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vcol_u = __riscv_vadd_vx_u32m1(vid, (unsigned int)c, vl);
                vint32m1_t vcol = __riscv_vreinterpret_v_u32m1_i32m1(vcol_u);
                vint32m1_t vbias = __riscv_vmul_vx_i32m1(vcol, 17, vl);
                vbias = __riscv_vadd_vx_i32m1(vbias, row_bias, vl);
                vint32m1_t vchk = __riscv_vadd_vv_i32m1(v_out, vbias, vl);
                vint32m1_t vxor = __riscv_vredxor_vs_i32m1_i32m1(vchk, __riscv_vmv_v_x_i32m1(0, 1), vl);
                checksum ^= __riscv_vmv_x_s_i32m1_i32(vxor);

                c += (int)vl;
            }
            r++;
            continue;
        }

        if (cols > 0) {
            int out_val = src_row[0];
            dst_row[0] = out_val;
            checksum ^= (out_val + row_bias);
        }

        const int *src_up_row = src + (r - 1) * src_stride;
        const int *src_dn_row = src + (r + 1) * src_stride;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            vint32m1_t v_up_left = __riscv_vle32_v_i32m1(src_up_row + c - 1, vl);
            vint32m1_t v_up = __riscv_vle32_v_i32m1(src_up_row + c, vl);
            vint32m1_t v_up_right = __riscv_vle32_v_i32m1(src_up_row + c + 1, vl);
            vint32m1_t v_mid_left = __riscv_vle32_v_i32m1(src_row + c - 1, vl);
            vint32m1_t v_center = __riscv_vle32_v_i32m1(src_row + c, vl);
            vint32m1_t v_mid_right = __riscv_vle32_v_i32m1(src_row + c + 1, vl);
            vint32m1_t v_dn_left = __riscv_vle32_v_i32m1(src_dn_row + c - 1, vl);
            vint32m1_t v_dn = __riscv_vle32_v_i32m1(src_dn_row + c, vl);
            vint32m1_t v_dn_right = __riscv_vle32_v_i32m1(src_dn_row + c + 1, vl);

            vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_up_left, v_up, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_up_right, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_mid_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_mid_right, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_left, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn, vl);
            v_sum = __riscv_vadd_vv_i32m1(v_sum, v_dn_right, vl);

            vint32m1_t vsign = __riscv_vsra_vx_i32m1(v_center, 31, vl);
            vuint32m1_t vusign = __riscv_vreinterpret_v_i32m1_u32m1(vsign);
            vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(v_center);
            vmag = __riscv_vxor_vv_u32m1(vmag, vusign, vl);
            vmag = __riscv_vsub_vv_u32m1(vmag, vusign, vl);

            vint32m1_t vdigits = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vbool32_t ge10 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10, vl), vl);
            vbool32_t ge100 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100, vl), vl);
            vbool32_t ge1000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000, vl), vl);
            vbool32_t ge10000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10000, vl), vl);
            vbool32_t ge100000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100000, vl), vl);
            vbool32_t ge1000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000000, vl), vl);
            vbool32_t ge10000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 10000000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge10000000, vl), vl);
            vbool32_t ge100000000 = __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 100000000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge100000000, vl), vl);
            vbool32_t ge1000000000 =
                __riscv_vmnot_m_b32(__riscv_vmsltu_vx_u32m1_b32(vmag, 1000000000U, vl), vl);
            vdigits = __riscv_vadd_vv_i32m1(vdigits, __riscv_vmerge_vxm_i32m1(vzero, 1, ge1000000000, vl), vl);

            vint32m1_t v_prod = __riscv_vmul_vv_i32m1(vdigits, v_center, vl);
            vint32m1_t v_out = __riscv_vadd_vv_i32m1(v_sum, v_prod, vl);
            __riscv_vse32_v_i32m1(dst_row + c, v_out, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vcol_u = __riscv_vadd_vx_u32m1(vid, (unsigned int)c, vl);
            vint32m1_t vcol = __riscv_vreinterpret_v_u32m1_i32m1(vcol_u);
            vint32m1_t vbias = __riscv_vmul_vx_i32m1(vcol, 17, vl);
            vbias = __riscv_vadd_vx_i32m1(vbias, row_bias, vl);
            vint32m1_t vchk = __riscv_vadd_vv_i32m1(v_out, vbias, vl);
            vint32m1_t vxor = __riscv_vredxor_vs_i32m1_i32m1(vchk, __riscv_vmv_v_x_i32m1(0, 1), vl);
            checksum ^= __riscv_vmv_x_s_i32m1_i32(vxor);

            c += (int)vl;
        }

        if (cols > 1) {
            int c_last = cols - 1;
            int out_val = src_row[c_last];
            dst_row[c_last] = out_val;
            checksum ^= (out_val + (row_bias + c_last * 17));
        }

        r++;
    }

    return checksum;
}
