/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1960
 * Dataset record id: teacher::codenet_46cca90be48d63cb_variant_a::grounded_direct_v1
 * sample_id: codenet_46cca90be48d63cb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int adjust_stride_histogram(int *data, int length, int rounds, int stride)
{
    int round;
    int total_delta = 0;

    if (data == 0 || length <= 0 || rounds <= 0 || stride <= 0) {
        return 0;
    }

    for (round = 0; round < rounds; ++round) {
        int bins[10];
        int i;
        int sampled = 0;
        int target;

        for (i = 0; i < 10; ++i) {
            bins[i] = 0;
        }

        for (i = 0; i < length; i += stride) {
            int idx = data[i] % 10;
            if (idx < 0) {
                idx += 10;
            }
            bins[idx] += 1;
            sampled += 1;
        }

        target = (sampled + 9) / 10;

        for (i = 0; i < length; i += stride) {
            int before = data[i];
            int idx = before % 10;

            if (idx < 0) {
                idx += 10;
            }

            if (bins[idx] > target) {
                data[i] = before - 1;
            } else if (bins[idx] < target) {
                data[i] = before + 1;
            } else if (((i / stride) + round) % 3 == 0) {
                data[i] = before + (idx < 5 ? 1 : -1);
            }

            if (data[i] >= before) {
                total_delta += data[i] - before;
            } else {
                total_delta += before - data[i];
            }
        }
    }

    return total_delta;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int adjust_stride_histogram(int *data, int length, int rounds, int stride)
{
    int total_delta = 0;

    if (data == 0 || length <= 0 || rounds <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int sampled = 0;
    for (int i = 0; i < length; i += stride) {
        sampled += 1;
    }

    for (int round = 0; round < rounds; ++round) {
        int bins[10];
        int target;

        for (int i = 0; i < 10; ++i) {
            bins[i] = 0;
        }

        for (int i = 0; i < length; i += stride) {
            int idx = data[i] % 10;
            if (idx < 0) {
                idx += 10;
            }
            bins[idx] += 1;
        }

        target = (sampled + 9) / 10;

        int k = 0;
        size_t vl = __riscv_vsetvl_e32m1((size_t)sampled);
        if ((int)vl > 0) {
            int vec_end = sampled - (sampled % (int)vl);
            vint32m1_t vdelta_acc = __riscv_vmv_v_x_i32m1(0, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vnegone = __riscv_vmv_v_x_i32m1(-1, vl);
            vint32m1_t vten = __riscv_vmv_v_x_i32m1(10, vl);
            vint32m1_t vfive = __riscv_vmv_v_x_i32m1(5, vl);
            vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);

            for (; k < vec_end; k += (int)vl) {
                int *base = data + (ptrdiff_t)k * (ptrdiff_t)stride;
                vint32m1_t vbefore = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vbefore, 10, vl);
                vbool32_t m_rem_neg = __riscv_vmslt_vv_i32m1_b32(vrem, vzero, vl);
                vint32m1_t vrem_p10 = __riscv_vadd_vv_i32m1(vrem, vten, vl);
                vint32m1_t vidx = __riscv_vmerge_vvm_i32m1(vrem, vrem_p10, m_rem_neg, vl);

                vint32m1_t voff = __riscv_vmul_vx_i32m1(vidx, (int)sizeof(int), vl);
                vint32m1_t vbins = __riscv_vluxei32_v_i32m1((const int32_t *)bins, __riscv_vreinterpret_v_i32m1_u32m1(voff), vl);

                vbool32_t m_hi = __riscv_vmslt_vv_i32m1_b32(vtarget, vbins, vl);
                vbool32_t m_lo = __riscv_vmslt_vv_i32m1_b32(vbins, vtarget, vl);
                vbool32_t m_eq = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_hi, vl), __riscv_vmnot_m_b32(m_lo, vl), vl);

                vint32m1_t vafter = vbefore;
                vint32m1_t vdec = __riscv_vsub_vx_i32m1(vbefore, 1, vl);
                vint32m1_t vinc = __riscv_vadd_vx_i32m1(vbefore, 1, vl);
                vafter = __riscv_vmerge_vvm_i32m1(vafter, vdec, m_hi, vl);
                vafter = __riscv_vmerge_vvm_i32m1(vafter, vinc, m_lo, vl);

                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (unsigned int)(k + round), vl);
                vuint32m1_t vmod = __riscv_vremu_vx_u32m1(vindex, 3, vl);
                vbool32_t m_mod0 = __riscv_vmseq_vx_u32m1_b32(vmod, 0, vl);
                vbool32_t m_period = __riscv_vmand_mm_b32(m_eq, m_mod0, vl);

                vbool32_t m_lt5 = __riscv_vmslt_vv_i32m1_b32(vidx, vfive, vl);
                vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vnegone, vone, m_lt5, vl);
                vint32m1_t vafter2 = __riscv_vadd_vv_i32m1(vbefore, vsel, vl);
                vafter = __riscv_vmerge_vvm_i32m1(vafter, vafter2, m_period, vl);

                vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vafter, vbefore, vl);
                vbool32_t m_diff_neg = __riscv_vmslt_vv_i32m1_b32(vdiff, vzero, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_diff_neg, vl);
                vdelta_acc = __riscv_vadd_vv_i32m1(vdelta_acc, vabs, vl);

                __riscv_vsse32_v_i32m1(base, byte_stride, vafter, vl);
            }

            vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vdelta_acc, vzero, vl);
            total_delta += __riscv_vmv_x_s_i32m1_i32(red);
        }

        for (; k < sampled; ++k) {
            int *p = data + (ptrdiff_t)k * (ptrdiff_t)stride;
            int before = *p;
            int idx = before % 10;
            if (idx < 0) {
                idx += 10;
            }

            int after = before;
            if (bins[idx] > target) {
                after = before - 1;
            } else if (bins[idx] < target) {
                after = before + 1;
            } else if (((k + round) % 3) == 0) {
                after = before + (idx < 5 ? 1 : -1);
            }
            *p = after;
            total_delta += after >= before ? (after - before) : (before - after);
        }
    }

    return total_delta;
}
