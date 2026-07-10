/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4156
 * Dataset record id: teacher::codenet_9fdb9942b3c7c39d_variant_a::grounded_direct_v1
 * sample_id: codenet_9fdb9942b3c7c39d_variant_a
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
long long reduce_prefix_segments(const int *values, int n, int idx, int stride, int threshold) {
    if (values == 0 || n <= 0 || idx < 0 || stride <= 0) {
        return 0;
    }
    if (idx >= n) {
        idx = n - 1;
    }

    long long total = 0;
    while (idx >= 0) {
        int width = (idx + 1) & (-(idx + 1));
        if (width <= 0) {
            width = 1;
        }

        int start = idx - width + 1;
        if (start < 0) {
            start = 0;
        }

        for (int i = idx; i >= start; i -= stride) {
            int x = *(values + i);
            if (((i / stride) & 1) != 0) {
                if (x > threshold) {
                    total += (long long)(x - threshold);
                }
            } else {
                if (x < threshold) {
                    total += (long long)(threshold - x);
                }
            }
        }

        idx = start - 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_prefix_segments(const int *values, int n, int idx, int stride, int threshold)
{
    if (values == 0 || n <= 0 || idx < 0 || stride <= 0) {
        return 0;
    }
    if (idx >= n) {
        idx = n - 1;
    }

    long long total = 0;
    ptrdiff_t byte_stride = -((ptrdiff_t)stride * (ptrdiff_t)sizeof(int));

    while (idx >= 0) {
        int width = (idx + 1) & (-(idx + 1));
        if (width <= 0) {
            width = 1;
        }

        int start = idx - width + 1;
        if (start < 0) {
            start = 0;
        }

        int remaining = (idx - start) / stride + 1;
        int cur = idx;

        if (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
            vbool32_t m_lane_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);
            vbool32_t m_lane_even = __riscv_vmnot_m_b32(m_lane_odd, vl);

            vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vth = __riscv_vmv_v_x_i32m1(threshold, vl);
            vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vl);

            int rem = remaining;
            while (rem >= (int)vl) {
                vint32m1_t vx = __riscv_vlse32_v_i32m1(values + cur, byte_stride, vl);

                int base_parity = (cur / stride) & 1;
                vbool32_t m_oddbranch = base_parity ? m_lane_even : m_lane_odd;
                vbool32_t m_evenbranch = __riscv_vmnot_m_b32(m_oddbranch, vl);

                vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(vx, threshold, vl);
                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vx, threshold, vl);

                vbool32_t m_take_odd = __riscv_vmand_mm_b32(m_oddbranch, m_gt, vl);
                vbool32_t m_take_even = __riscv_vmand_mm_b32(m_evenbranch, m_lt, vl);

                vint32m1_t diff_odd = __riscv_vsub_vx_i32m1(vx, threshold, vl);
                vint32m1_t diff_even = __riscv_vsub_vv_i32m1(vth, vx, vl);

                vint32m1_t vcontrib = vzero32;
                vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, diff_odd, m_take_odd, vl);
                vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, diff_even, m_take_even, vl);

                vint64m2_t vcontrib64 = __riscv_vsext_vf2_i64m2(vcontrib, vl);
                vsum64 = __riscv_vadd_vv_i64m2(vsum64, vcontrib64, vl);

                cur -= (int)vl * stride;
                rem -= (int)vl;
            }

            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum64, vinit, vl);
            total += (long long)__riscv_vmv_x_s_i64m1_i64(vred);

            for (int t = 0; t < rem; ++t) {
                int x = values[cur];
                if (((cur / stride) & 1) != 0) {
                    if (x > threshold) {
                        total += (long long)(x - threshold);
                    }
                } else {
                    if (x < threshold) {
                        total += (long long)(threshold - x);
                    }
                }
                cur -= stride;
            }
        }

        idx = start - 1;
    }

    return total;
}
