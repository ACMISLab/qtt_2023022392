/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4307
 * Dataset record id: teacher::codenet_a52a40b3eb28b0f3_variant_a::grounded_direct_v1
 * sample_id: codenet_a52a40b3eb28b0f3_variant_a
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
int best_weighted_stride_gain(const int *base, const int *cost, int n, int stride, int bonus_threshold, int bonus, int *best_end_index) {
    if (best_end_index != 0) {
        *best_end_index = -1;
    }
    if (base == 0 || cost == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int running_gain = 0;
    int best_gain = 0;
    int best_end = -1;

    for (int i = 0; i < n; i += stride) {
        int gain = *(base + i) - *(cost + i);
        if (gain >= bonus_threshold) {
            gain += bonus;
        }

        running_gain += gain;
        if (running_gain < 0) {
            running_gain = 0;
        } else if (running_gain > best_gain) {
            best_gain = running_gain;
            best_end = i;
        }
    }

    if (best_end_index != 0) {
        *best_end_index = best_end;
    }
    return best_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int best_weighted_stride_gain(const int *base, const int *cost, int n, int stride, int bonus_threshold, int bonus, int *best_end_index)
{
    if (best_end_index != 0) {
        *best_end_index = -1;
    }
    if (base == 0 || cost == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    const int count = 1 + (n - 1) / stride;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    int prefix_sum = 0;
    int min_prefix = 0;
    int best_gain = 0;
    int best_end = -1;

    for (int k = 0; k < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - k));
        const int *base_ptr = base + (ptrdiff_t)k * (ptrdiff_t)stride;
        const int *cost_ptr = cost + (ptrdiff_t)k * (ptrdiff_t)stride;

        vint32m1_t vb = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vl);
        vint32m1_t vc = __riscv_vlse32_v_i32m1(cost_ptr, byte_stride, vl);
        vint32m1_t vgain = __riscv_vsub_vv_i32m1(vb, vc, vl);

        vbool32_t m_bonus = __riscv_vmsge_vx_i32m1_b32(vgain, bonus_threshold, vl);
        vgain = __riscv_vadd_vx_i32m1_m(m_bonus, vgain, bonus, vl);

        vint32m1_t vpref = vgain;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vmv_v_x_i32m1(0, vl);
            vshift = __riscv_vslideup_vx_i32m1(vshift, vpref, off, vl);
            vpref = __riscv_vadd_vv_i32m1(vpref, vshift, vl);
        }

        vint32m1_t vq = __riscv_vadd_vx_i32m1(vpref, prefix_sum, vl);

        vint32m1_t vminpref = vq;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vfill, vminpref, off, vl);
            vminpref = __riscv_vmin_vv_i32m1(vminpref, vshift, vl);
        }

        vint32m1_t vmin_prev = __riscv_vmv_v_x_i32m1(min_prefix, vl);
        {
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(0x7fffffff, vl);
            vint32m1_t vshift = __riscv_vslideup_vx_i32m1(vfill, vminpref, 1, vl);
            vmin_prev = __riscv_vmin_vv_i32m1(vmin_prev, vshift, vl);
        }

        vint32m1_t vcand = __riscv_vsub_vv_i32m1(vq, vmin_prev, vl);
        vcand = __riscv_vmax_vx_i32m1(vcand, 0, vl);

        vint32m1_t vmaxpref = vcand;
        for (size_t off = 1; off < vl; off <<= 1) {
            vint32m1_t vshift = __riscv_vmv_v_x_i32m1(0, vl);
            vshift = __riscv_vslideup_vx_i32m1(vshift, vmaxpref, off, vl);
            vmaxpref = __riscv_vmax_vv_i32m1(vmaxpref, vshift, vl);
        }

        const vint32m1_t vmax_last = __riscv_vslidedown_vx_i32m1(vmaxpref, (long)(vl - 1), vl);
        const int block_best = __riscv_vmv_x_s_i32m1_i32(vmax_last);
        if (block_best > best_gain) {
            vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vcand, block_best, vl);
            long pos = __riscv_vfirst_m_b32(m_eq, vl);
            best_gain = block_best;
            best_end = (int)((long)(k + (int)pos) * (long)stride);
        }

        const vint32m1_t vq_last = __riscv_vslidedown_vx_i32m1(vq, (long)(vl - 1), vl);
        prefix_sum = __riscv_vmv_x_s_i32m1_i32(vq_last);

        const vint32m1_t vmin_last = __riscv_vslidedown_vx_i32m1(vminpref, (long)(vl - 1), vl);
        const int block_min = __riscv_vmv_x_s_i32m1_i32(vmin_last);
        if (block_min < min_prefix) {
            min_prefix = block_min;
        }

        k += (int)vl;
    }

    if (best_end_index != 0) {
        *best_end_index = best_end;
    }
    return best_gain;
}
