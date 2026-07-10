/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6312
 * Dataset record id: teacher::codenet_2ef1cce5c9961c0c_variant_a::skeleton_first_v1
 * sample_id: codenet_2ef1cce5c9961c0c_variant_a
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
int reduce_strided_lanes(const int *input, int n, int stride, int threshold, int out[4]) {
    int locked = 0;
    int total = 0;

    if (input == 0 || out == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = 0;
    }

    for (int pass = 0; pass < 3; ++pass) {
        for (int lane = 0; lane < 4; ++lane) {
            if ((locked & (1 << lane)) != 0 || lane >= n) {
                continue;
            }

            int gain = 0;
            const int *p = input + lane;

            for (int idx = lane; idx < n; idx += stride) {
                int v = *p;
                p += stride;

                if (v >= threshold) {
                    gain += v - threshold;
                } else if (v <= -threshold) {
                    gain += (-v) - threshold;
                } else if (((idx + pass) & 1) != 0 && v > 0) {
                    gain += 1;
                }

                if (gain > out[lane]) {
                    out[lane] = gain;
                }
            }

            if (out[lane] >= threshold * (pass + 1)) {
                locked |= 1 << lane;
            }
        }
    }

    for (int lane = 0; lane < 4; ++lane) {
        if ((locked & (1 << lane)) == 0 && out[lane] > 0) {
            out[lane] -= out[lane] / 4;
        }
        total += out[lane];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_lanes(const int *input, int n, int stride, int threshold, int out[4])
{
    int locked = 0;
    int total = 0;

    if (input == 0 || out == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (int lane = 0; lane < 4; ++lane) {
        out[lane] = 0;
    }

    for (int pass = 0; pass < 3; ++pass) {
        for (int lane_base = 0; lane_base < 4; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - lane_base));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vlane = __riscv_vadd_vx_u32m1(vid, (uint32_t)lane_base, vl);

            vuint32m1_t vlock = __riscv_vmv_v_x_u32m1((uint32_t)locked, vl);
            vuint32m1_t vlock_shift = __riscv_vsrl_vv_u32m1(vlock, vlane, vl);
            vuint32m1_t vlock_bit = __riscv_vand_vx_u32m1(vlock_shift, 1u, vl);
            vbool32_t m_not_locked = __riscv_vmseq_vx_u32m1_b32(vlock_bit, 0u, vl);

            vint32m1_t outv = __riscv_vle32_v_i32m1((const int32_t *)(out + lane_base), vl);
            vint32m1_t gainv = __riscv_vmv_v_x_i32m1(0, vl);

            int max_steps = (n + stride - 1) / stride;
            for (int t = 0; t < max_steps; ++t) {
                int base_idx = lane_base + t * stride;
                if (base_idx >= n) {
                    break;
                }

                int remaining = n - base_idx;
                vbool32_t m_inbounds = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vl);
                vbool32_t m_step = __riscv_vmand_mm_b32(m_inbounds, m_not_locked, vl);

                vint32m1_t v = __riscv_vle32_v_i32m1_m(m_step, (const int32_t *)(input + base_idx), vl);

                const int thr_neg = -threshold;
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, threshold, vl);
                vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(v, thr_neg, vl);

                vint32m1_t vthr = __riscv_vmv_v_x_i32m1(threshold, vl);
                vint32m1_t vminus_thr = __riscv_vsub_vv_i32m1(v, vthr, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vl);
                vint32m1_t vneg_minus_thr = __riscv_vsub_vv_i32m1(vneg, vthr, vl);

                vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vlane, (uint32_t)(t * stride + pass), vl);
                vuint32m1_t vidx_and1 = __riscv_vand_vx_u32m1(vidx_u, 1u, vl);
                vbool32_t m_parity = __riscv_vmsne_vx_u32m1_b32(vidx_and1, 0u, vl);

                vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(v, 0, vl);
                vbool32_t m_ge_or_le = __riscv_vmor_mm_b32(m_ge, m_le, vl);
                vbool32_t m_mid = __riscv_vmnot_m_b32(m_ge_or_le, vl);
                vbool32_t m_odd_pos = __riscv_vmand_mm_b32(m_parity, m_pos, vl);
                vbool32_t m_bump = __riscv_vmand_mm_b32(m_mid, m_odd_pos, vl);

                vint32m1_t contrib = vzero;
                contrib = __riscv_vmerge_vvm_i32m1(contrib, vminus_thr, m_ge, vl);
                contrib = __riscv_vmerge_vvm_i32m1(contrib, vneg_minus_thr, m_le, vl);
                contrib = __riscv_vmerge_vxm_i32m1(contrib, 1, m_bump, vl);

                gainv = __riscv_vadd_vv_i32m1_m(m_step, gainv, contrib, vl);
                outv = __riscv_vmax_vv_i32m1_m(m_step, outv, gainv, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + lane_base), outv, vl);
            lane_base += (int)vl;
        }

        for (int lane = 0; lane < 4; ++lane) {
            if ((locked & (1 << lane)) == 0 && lane < n && out[lane] >= threshold * (pass + 1)) {
                locked |= 1 << lane;
            }
        }
    }

    for (int lane = 0; lane < 4; ++lane) {
        if ((locked & (1 << lane)) == 0 && out[lane] > 0) {
            out[lane] -= out[lane] / 4;
        }
        total += out[lane];
    }

    return total;
}
