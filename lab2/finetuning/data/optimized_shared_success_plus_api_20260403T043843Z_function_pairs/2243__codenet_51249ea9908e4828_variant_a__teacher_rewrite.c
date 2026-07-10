/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2243
 * Dataset record id: teacher::codenet_51249ea9908e4828_variant_a::grounded_direct_v1
 * sample_id: codenet_51249ea9908e4828_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int update_strided_segments(const int *input, int n, const int *limits, int limit_count, int stride, int *output, int *segment_sum) {
    if (!input || !limits || !output || !segment_sum || n <= 0 || limit_count <= 0 || stride <= 0) {
        return 0;
    }

    int cursor = 0;
    int state = 3;
    int grand_total = 0;

    for (int s = 0; s < limit_count; ++s) {
        int len = limits[s];
        if (len < 0) {
            len = 0;
        }

        int acc = 0;
        int base = cursor % n;

        for (int j = 0; j < len; ++j) {
            int idx = base + j * stride;
            if (idx >= n) {
                break;
            }

            int candidate = input[idx] + (state % 7);
            if (candidate > output[idx]) {
                output[idx] = candidate;
            } else {
                output[idx] -= (output[idx] - candidate) / 2;
            }

            if ((idx & 1) == 0) {
                acc += output[idx];
            } else {
                acc -= output[idx];
            }

            state += 1 + (input[idx] & 1);
        }

        segment_sum[s] = acc;
        grand_total += acc;
        cursor += len;
    }

    return grand_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_strided_segments(const int *input, int n, const int *limits, int limit_count, int stride, int *output, int *segment_sum)
{
    if (!input || !limits || !output || !segment_sum || n <= 0 || limit_count <= 0 || stride <= 0) {
        return 0;
    }

    int cursor = 0;
    int state = 3;
    int grand_total = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int stride_is_odd = stride & 1;

    for (int s = 0; s < limit_count; ++s) {
        int len = limits[s];
        if (len < 0) {
            len = 0;
        }

        int base = cursor % n;
        int max_count = ((n - 1) - base) / stride + 1;
        int count = len < max_count ? len : max_count;
        int acc = 0;

        if (count > 0) {
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
            vuint32m1_t vidmax = __riscv_vid_v_u32m1(vlmax);

            int j = 0;
            while (j < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - j));

                const int *in_ptr = input + base + j * stride;
                int *out_ptr = output + base + j * stride;

                vint32m1_t vin = __riscv_vlse32_v_i32m1((const int32_t *)in_ptr, byte_stride, vl);
                vint32m1_t vout_old = __riscv_vlse32_v_i32m1((const int32_t *)out_ptr, byte_stride, vl);

                vint32m1_t vlsb = __riscv_vand_vx_i32m1(vin, 1, vl);
                vint32m1_t vinc = __riscv_vadd_vx_i32m1(vlsb, 1, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vpref = vinc;
                for (size_t offset = 1; offset < vl; offset <<= 1) {
                    vint32m1_t shifted = __riscv_vslideup_vx_i32m1(vzero, vpref, offset, vl);
                    vpref = __riscv_vadd_vv_i32m1(vpref, shifted, vl);
                }
                vint32m1_t vex = __riscv_vslide1up_vx_i32m1(vpref, 0, vl);

                int state_mod_start = state % 7;
                vint32m1_t vstate_mod = __riscv_vadd_vx_i32m1(vex, state_mod_start, vl);
                vstate_mod = __riscv_vrem_vx_i32m1(vstate_mod, 7, vl);

                vint32m1_t vcand = __riscv_vadd_vv_i32m1(vin, vstate_mod, vl);
                vbool32_t m_gt = __riscv_vmsgt_vv_i32m1_b32(vcand, vout_old, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vout_old, vcand, vl);
                vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vdiff, 2, vl);
                vint32m1_t velse = __riscv_vsub_vv_i32m1(vout_old, vhalf, vl);
                vint32m1_t vout_new = __riscv_vmerge_vvm_i32m1(velse, vcand, m_gt, vl);
                __riscv_vsse32_v_i32m1((int32_t *)out_ptr, byte_stride, vout_new, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vj = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
                vuint32m1_t vpar;
                if (!stride_is_odd) {
                    vpar = __riscv_vmv_v_x_u32m1((uint32_t)(base & 1), vl);
                } else {
                    vpar = __riscv_vand_vx_u32m1(vj, 1u, vl);
                    if (base & 1) {
                        vpar = __riscv_vxor_vx_u32m1(vpar, 1u, vl);
                    }
                }
                vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vout_new, vl);
                vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vneg, vout_new, m_even, vl);

                if (vl == vlmax) {
                    vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vlmax);
                } else {
                    vbool32_t m_act = __riscv_vmsltu_vx_u32m1_b32(vidmax, (uint32_t)vl, vlmax);
                    vacc = __riscv_vadd_vv_i32m1_m(m_act, vacc, vcontrib, vlmax);
                }

                vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vlsb, 0, vl);
                state += (int)vl + (int)__riscv_vcpop_m_b32(m_odd, vl);
                j += (int)vl;
            }

            acc = __riscv_vmv_x_s_i32m1_i32(
                __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax));
        }

        segment_sum[s] = acc;
        grand_total += acc;
        cursor += len;
    }

    return grand_total;
}
