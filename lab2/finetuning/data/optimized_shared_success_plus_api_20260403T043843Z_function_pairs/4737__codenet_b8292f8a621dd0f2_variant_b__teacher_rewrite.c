/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4737
 * Dataset record id: teacher::codenet_b8292f8a621dd0f2_variant_b::grounded_direct_v1
 * sample_id: codenet_b8292f8a621dd0f2_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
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
void matrix_adaptive_stencil(const float *src, float *dst, int rows, int cols, float bias)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;

            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                dst[idx] = src[idx];
                c++;
                continue;
            }

            float center = src[idx];
            float low_sum = 0.0f, high_sum = 0.0f, near_sum = 0.0f;
            int low_cnt = 0, high_cnt = 0, near_cnt = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr == r && cc == c) {
                        cc++;
                        continue;
                    }

                    float v = src[rr * cols + cc];
                    if (v > center + bias) {
                        high_sum += v;
                        high_cnt++;
                    } else if (v < center - bias) {
                        low_sum += v;
                        low_cnt++;
                    } else {
                        near_sum += v;
                        near_cnt++;
                    }

                    cc++;
                }
                rr++;
            }

            if (high_cnt > low_cnt && high_cnt >= near_cnt) {
                dst[idx] = (high_sum + center) / (float)(high_cnt + 1);
            } else if (low_cnt > high_cnt && low_cnt >= near_cnt) {
                dst[idx] = (low_sum + center) / (float)(low_cnt + 1);
            } else if (near_cnt > 0) {
                dst[idx] = (near_sum + center) / (float)(near_cnt + 1);
            } else {
                dst[idx] = center;
            }

            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_adaptive_stencil(const float *src, float *dst, int rows, int cols, float bias)
{
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    if (rows < 3 || cols < 3) {
        int total = rows * cols;
        int i = 0;
        while (i < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(src + i, vl);
            __riscv_vse32_v_f32m1(dst + i, v, vl);
            i += (int)vl;
        }
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vfloat32m1_t vtop = __riscv_vle32_v_f32m1(src + c, vl);
            vfloat32m1_t vbot = __riscv_vle32_v_f32m1(src + (rows - 1) * cols + c, vl);
            __riscv_vse32_v_f32m1(dst + c, vtop, vl);
            __riscv_vse32_v_f32m1(dst + (rows - 1) * cols + c, vbot, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; r++) {
        int row_base = r * cols;
        dst[row_base] = src[row_base];
        dst[row_base + cols - 1] = src[row_base + cols - 1];

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            const float *center_ptr = src + row_base + c;

            vfloat32m1_t vcenter = __riscv_vle32_v_f32m1(center_ptr, vl);
            vfloat32m1_t vhigh_thr = __riscv_vfadd_vf_f32m1(vcenter, bias, vl);
            vfloat32m1_t vlow_thr = __riscv_vfadd_vf_f32m1(vcenter, -bias, vl);

            vfloat32m1_t vhigh_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vlow_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vfloat32m1_t vnear_sum = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            vint32m1_t vhigh_cnt = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vlow_cnt = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vnear_cnt = __riscv_vmv_v_x_i32m1(0, vl);

            const vfloat32m1_t vzero_f = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            const vint32m1_t vzero_i = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone_i = __riscv_vmv_v_x_i32m1(1, vl);

            const float *up_ptr = center_ptr - cols;
            const float *dn_ptr = center_ptr + cols;

            vfloat32m1_t vnb;
            vbool32_t mh, ml, ma, mn;

            vnb = __riscv_vle32_v_f32m1(up_ptr - 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(up_ptr, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(up_ptr + 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(center_ptr - 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(center_ptr + 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(dn_ptr - 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(dn_ptr, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vnb = __riscv_vle32_v_f32m1(dn_ptr + 1, vl);
            mh = __riscv_vmfgt_vv_f32m1_b32(vnb, vhigh_thr, vl);
            ml = __riscv_vmflt_vv_f32m1_b32(vnb, vlow_thr, vl);
            ma = __riscv_vmor_mm_b32(mh, ml, vl);
            mn = __riscv_vmnot_m_b32(ma, vl);
            vhigh_sum = __riscv_vfadd_vv_f32m1(vhigh_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mh, vl), vl);
            vlow_sum = __riscv_vfadd_vv_f32m1(vlow_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, ml, vl), vl);
            vnear_sum = __riscv_vfadd_vv_f32m1(vnear_sum, __riscv_vmerge_vvm_f32m1(vzero_f, vnb, mn, vl), vl);
            vhigh_cnt = __riscv_vadd_vv_i32m1(vhigh_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mh, vl), vl);
            vlow_cnt = __riscv_vadd_vv_i32m1(vlow_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, ml, vl), vl);
            vnear_cnt = __riscv_vadd_vv_i32m1(vnear_cnt, __riscv_vmerge_vvm_i32m1(vzero_i, vone_i, mn, vl), vl);

            vbool32_t mh_gt_ml = __riscv_vmsgt_vv_i32m1_b32(vhigh_cnt, vlow_cnt, vl);
            vbool32_t mh_lt_mn = __riscv_vmslt_vv_i32m1_b32(vhigh_cnt, vnear_cnt, vl);
            vbool32_t mh_ge_mn = __riscv_vmnot_m_b32(mh_lt_mn, vl);
            vbool32_t mask_high_best = __riscv_vmand_mm_b32(mh_gt_ml, mh_ge_mn, vl);

            vbool32_t ml_gt_mh = __riscv_vmsgt_vv_i32m1_b32(vlow_cnt, vhigh_cnt, vl);
            vbool32_t ml_lt_mn = __riscv_vmslt_vv_i32m1_b32(vlow_cnt, vnear_cnt, vl);
            vbool32_t ml_ge_mn = __riscv_vmnot_m_b32(ml_lt_mn, vl);
            vbool32_t mask_low_best = __riscv_vmand_mm_b32(ml_gt_mh, ml_ge_mn, vl);

            vbool32_t mask_best = __riscv_vmor_mm_b32(mask_high_best, mask_low_best, vl);
            vbool32_t mask_near_pos = __riscv_vmsgt_vx_i32m1_b32(vnear_cnt, 0, vl);
            vbool32_t mask_near_best = __riscv_vmand_mm_b32(mask_near_pos, __riscv_vmnot_m_b32(mask_best, vl), vl);

            vint32m1_t vhigh_denom_i = __riscv_vadd_vx_i32m1(vhigh_cnt, 1, vl);
            vint32m1_t vlow_denom_i = __riscv_vadd_vx_i32m1(vlow_cnt, 1, vl);
            vint32m1_t vnear_denom_i = __riscv_vadd_vx_i32m1(vnear_cnt, 1, vl);

            vfloat32m1_t vhigh_denom = __riscv_vfcvt_f_x_v_f32m1(vhigh_denom_i, vl);
            vfloat32m1_t vlow_denom = __riscv_vfcvt_f_x_v_f32m1(vlow_denom_i, vl);
            vfloat32m1_t vnear_denom = __riscv_vfcvt_f_x_v_f32m1(vnear_denom_i, vl);

            vfloat32m1_t vhigh_val = __riscv_vfdiv_vv_f32m1(__riscv_vfadd_vv_f32m1(vhigh_sum, vcenter, vl), vhigh_denom, vl);
            vfloat32m1_t vlow_val = __riscv_vfdiv_vv_f32m1(__riscv_vfadd_vv_f32m1(vlow_sum, vcenter, vl), vlow_denom, vl);
            vfloat32m1_t vnear_val = __riscv_vfdiv_vv_f32m1(__riscv_vfadd_vv_f32m1(vnear_sum, vcenter, vl), vnear_denom, vl);

            vfloat32m1_t vout = vcenter;
            vout = __riscv_vmerge_vvm_f32m1(vout, vhigh_val, mask_high_best, vl);
            vout = __riscv_vmerge_vvm_f32m1(vout, vlow_val, mask_low_best, vl);
            vout = __riscv_vmerge_vvm_f32m1(vout, vnear_val, mask_near_best, vl);

            __riscv_vse32_v_f32m1(dst + row_base + c, vout, vl);
            c += (int)vl;
        }
    }
}
