/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6958
 * Dataset record id: teacher::codenet_91a6d1edadeef2d0_variant_a::grounded_direct_v1
 * sample_id: codenet_91a6d1edadeef2d0_variant_a
 * split: val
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
int smooth_stride_signal(int *x, int n, int stride, int max_delta) {
    if (x == 0 || n <= 0) return 0;
    if (stride < 1) stride = 1;
    if (max_delta < 0) max_delta = -max_delta;

    int total_adjust = 0;

    for (int lane = 0; lane < stride; ++lane) {
        int last = lane;
        for (int idx = lane + stride; idx < n; idx += stride) {
            int diff = x[idx] - x[last];
            if (diff > max_delta) {
                total_adjust += diff - max_delta;
                x[idx] = x[last] + max_delta;
            } else if (diff < -max_delta) {
                total_adjust += (-max_delta) - diff;
                x[idx] = x[last] - max_delta;
            }
            last = idx;
        }
    }

    for (int i = 1; i < n; ++i) {
        if (x[i] < x[i - 1]) {
            int mid = (x[i] + x[i - 1]) / 2;
            total_adjust += x[i - 1] - x[i];
            x[i - 1] = mid;
            x[i] = mid;
        }
    }

    return total_adjust;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_stride_signal(int *x, int n, int stride, int max_delta)
{
    if (x == 0 || n <= 0) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }
    if (max_delta < 0) {
        max_delta = -max_delta;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vdelta = __riscv_vmv_v_x_i32m1(max_delta, vlmax);
    const vint32m1_t vnegdelta = __riscv_vmv_v_x_i32m1(-max_delta, vlmax);

    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    const size_t stride_u = (size_t)stride;
    for (size_t base = stride_u; base < (size_t)n; base += stride_u) {
        size_t lanes_avail = (size_t)n - base;
        size_t lanes = lanes_avail < stride_u ? lanes_avail : stride_u;

        for (size_t lane_off = 0; lane_off < lanes; lane_off += vlmax) {
            const size_t rem = lanes - lane_off;
            const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const int *curp = x + (ptrdiff_t)(base + lane_off);
            const int *prevp = x + (ptrdiff_t)(base + lane_off - stride_u);

            const vint32m1_t vcur = __riscv_vle32_v_i32m1_m(active, curp, vlmax);
            const vint32m1_t vprev = __riscv_vle32_v_i32m1_m(active, prevp, vlmax);

            const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcur, vprev, vlmax);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vdiff, max_delta, vlmax);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vdiff, -max_delta, vlmax);
            m_hi = __riscv_vmand_mm_b32(m_hi, active, vlmax);
            m_lo = __riscv_vmand_mm_b32(m_lo, active, vlmax);

            const vint32m1_t adj_hi = __riscv_vsub_vv_i32m1(vdiff, vdelta, vlmax);
            const vint32m1_t adj_lo = __riscv_vsub_vv_i32m1(vnegdelta, vdiff, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m_hi, vacc, adj_hi, vlmax);
            vacc = __riscv_vadd_vv_i32m1_m(m_lo, vacc, adj_lo, vlmax);

            const vint32m1_t vclamp_hi = __riscv_vadd_vv_i32m1(vprev, vdelta, vlmax);
            const vint32m1_t vclamp_lo = __riscv_vadd_vv_i32m1(vprev, vnegdelta, vlmax);

            vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vcur, vclamp_hi, m_hi, vlmax);
            vnew = __riscv_vmerge_vvm_i32m1(vnew, vclamp_lo, m_lo, vlmax);

            __riscv_vse32_v_i32m1_m(active, (int *)curp, vnew, vlmax);
        }
    }

    int scalar_adjust = 0;
    for (int i = 1; i < n; ++i) {
        if (x[i] < x[i - 1]) {
            int mid = (x[i] + x[i - 1]) / 2;
            scalar_adjust += x[i - 1] - x[i];
            x[i - 1] = mid;
            x[i] = mid;
        }
    }

    const vint32m1_t vsum =
        __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    int total_adjust = __riscv_vmv_x_s_i32m1_i32(vsum);
    total_adjust += scalar_adjust;
    return total_adjust;
}
