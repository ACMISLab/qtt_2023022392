/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2990
 * Dataset record id: teacher::codenet_6ef167e3c12641ad_variant_a::grounded_direct_v1
 * sample_id: codenet_6ef167e3c12641ad_variant_a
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
int stride_histogram_peak_adjust(int *hist, int hist_len, const int *input, int input_len, int stride, int peak_cap)
{
    if (!hist || !input || hist_len <= 0 || input_len <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < input_len; i += stride) {
        int idx = input[i];
        if ((unsigned)idx < (unsigned)hist_len) {
            hist[idx] += 1;
        }
    }

    int max_count = hist[0];
    for (int i = 1; i < hist_len; ++i) {
        if (hist[i] > max_count) {
            max_count = hist[i];
        }
    }

    int weighted_sum = 0;
    for (int i = 0; i < hist_len; ++i) {
        int *slot = hist + i;
        if (*slot == max_count && max_count > peak_cap) {
            *slot = peak_cap;
        } else if (*slot > peak_cap) {
            *slot = peak_cap + ((*slot - peak_cap) >> 1);
        } else if (*slot < 0) {
            *slot = 0;
        }

        if ((i & 1) == 0) {
            weighted_sum += (*slot) * (i + 1);
        }
    }

    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_histogram_peak_adjust(int *hist, int hist_len, const int *input, int input_len, int stride, int peak_cap)
{
    if (!hist || !input || hist_len <= 0 || input_len <= 0 || stride <= 0) {
        return 0;
    }

    int sample_count = (input_len - 1) / stride + 1;
    const int *p = input;
    for (int s = 0; s < sample_count; ++s) {
        int idx = *p;
        if ((unsigned)idx < (unsigned)hist_len) {
            hist[idx] += 1;
        }
        p += stride;
    }

    int max_count = hist[0];
    for (int i = 1; i < hist_len; ++i) {
        if (hist[i] > max_count) {
            max_count = hist[i];
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)hist_len);
    vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vlmax);
    const int do_peak_cap = (max_count > peak_cap);

    for (int i = 0; i < hist_len; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(hist_len - i));
        const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        const vint32m1_t vhist = __riscv_vle32_v_i32m1(hist + i, vl);
        vint32m1_t vout = vhist;

        vbool32_t m_a;
        if (do_peak_cap) {
            m_a = __riscv_vmseq_vx_i32m1_b32(vhist, max_count, vl);
            vout = __riscv_vmerge_vxm_i32m1(vout, peak_cap, m_a, vl);
        } else {
            m_a = __riscv_vmseq_vx_i32m1_b32(vzero, 1, vl);
        }

        vbool32_t m_b = __riscv_vmsgt_vx_i32m1_b32(vhist, peak_cap, vl);
        m_b = __riscv_vmand_mm_b32(m_b, __riscv_vmnot_m_b32(m_a, vl), vl);

        const vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vhist, peak_cap, vl);
        const vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vdiff, 1, vl);
        const vint32m1_t vadj = __riscv_vadd_vx_i32m1(vhalf, peak_cap, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vadj, m_b, vl);

        vbool32_t m_c = __riscv_vmslt_vx_i32m1_b32(vhist, 0, vl);
        const vbool32_t m_ab = __riscv_vmor_mm_b32(m_a, m_b, vl);
        m_c = __riscv_vmand_mm_b32(m_c, __riscv_vmnot_m_b32(m_ab, vl), vl);
        vout = __riscv_vmerge_vxm_i32m1(vout, 0, m_c, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (unsigned)i, vl);
        vuint32m1_t vodd = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vodd, 0u, vl);

        const vint32m1_t vout_even = __riscv_vmerge_vvm_i32m1(vzero, vout, m_even, vl);
        const vuint32m1_t vidx1 = __riscv_vadd_vx_u32m1(vidx, 1u, vl);
        const vint32m1_t vidx1_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vidx1);
        const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vout_even, vidx1_i32, vl);
        vsum64 = __riscv_vadd_vv_i64m2(vsum64, vprod, vl);

        __riscv_vse32_v_i32m1(hist + i, vout, vl);
        i += (int)vl;
    }

    vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum64, vzero1, vlmax);
    long long weighted_sum = (long long)__riscv_vmv_x_s_i64m1_i64(vred);
    return (int)weighted_sum;
}
