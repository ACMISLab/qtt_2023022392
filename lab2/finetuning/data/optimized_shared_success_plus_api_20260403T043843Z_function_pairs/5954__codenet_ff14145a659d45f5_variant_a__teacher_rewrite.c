/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5954
 * Dataset record id: teacher::codenet_ff14145a659d45f5_variant_a::grounded_direct_v1
 * sample_id: codenet_ff14145a659d45f5_variant_a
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
int smooth_strided_residual(const int *input, int *output, int n, int stride, int clamp) {
    if (!input || !output || n <= 0 || stride <= 0 || clamp < 0) {
        return 0;
    }

    int reduced = 0;
    for (int lane = 0; lane < stride; ++lane) {
        int prev = 0;
        for (int idx = lane; idx < n; idx += stride) {
            int x = input[idx];
            int y;

            if (x > clamp) {
                y = clamp + (x - clamp) / 2;
            } else if (x < -clamp) {
                y = -clamp + (x + clamp) / 2;
            } else {
                y = x;
            }

            if (idx != lane && y > prev) {
                y -= (y - prev) / 3;
            }

            output[idx] = y;
            prev = y;
            reduced += y;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int smooth_strided_residual(const int *input, int *output, int n, int stride, int clamp)
{
    if (!input || !output || n <= 0 || stride <= 0 || clamp < 0) {
        return 0;
    }

    const int high = clamp;
    const int low = -clamp;

    if (stride == 1) {
        int reduced = 0;
        int prev = 0;
        for (int idx = 0; idx < n; ++idx) {
            int x = input[idx];
            int y;

            if (x > high) {
                y = high + (x - high) / 2;
            } else if (x < low) {
                y = low + (x - low) / 2;
            } else {
                y = x;
            }

            if (idx != 0 && y > prev) {
                y -= (y - prev) / 3;
            }

            output[idx] = y;
            prev = y;
            reduced += y;
        }
        return reduced;
    }

    int reduced = 0;

    for (int lane_base = 0; lane_base < stride && lane_base < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(stride - lane_base));

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vuint32m1_t uzero = __riscv_vmv_v_x_u32m1(0, vl);
        vint32m1_t vprev = vzero;
        vint32m1_t vsum = vzero;

        for (int base = lane_base, t = 0; base < n; base += stride, ++t) {
            uint32_t remaining = (uint32_t)(n - base);
            vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

            vint32m1_t vx = __riscv_vle32_v_i32m1_m(active, (const int32_t *)(input + base), vl);

            vbool32_t m_hi = __riscv_vmsgt_vx_i32m1_b32(vx, high, vl);
            vbool32_t m_lo = __riscv_vmslt_vx_i32m1_b32(vx, low, vl);

            vint32m1_t diff_hi = __riscv_vsub_vx_i32m1(vx, high, vl);
            vint32m1_t div2_hi = __riscv_vsra_vx_i32m1(diff_hi, 1, vl);
            vint32m1_t y_hi = __riscv_vadd_vx_i32m1(div2_hi, high, vl);

            vint32m1_t diff_lo = __riscv_vsub_vx_i32m1(vx, low, vl);
            vint32m1_t shr_lo = __riscv_vsra_vx_i32m1(diff_lo, 1, vl);
            vint32m1_t lsb_lo = __riscv_vand_vx_i32m1(diff_lo, 1, vl);
            vint32m1_t div2_lo = __riscv_vadd_vv_i32m1(shr_lo, lsb_lo, vl);
            vint32m1_t y_lo = __riscv_vadd_vx_i32m1(div2_lo, low, vl);

            vint32m1_t vy = __riscv_vmerge_vvm_i32m1(vx, y_hi, m_hi, vl);
            vy = __riscv_vmerge_vvm_i32m1(vy, y_lo, m_lo, vl);

            if (t != 0) {
                vbool32_t inc = __riscv_vmsgt_vv_i32m1_b32(vy, vprev, vl);
                inc = __riscv_vmand_mm_b32(inc, active, vl);

                vint32m1_t diff = __riscv_vsub_vv_i32m1(vy, vprev, vl);
                vuint32m1_t udiff = __riscv_vreinterpret_v_i32m1_u32m1(diff);
                vuint32m1_t udiff_m = __riscv_vmerge_vvm_u32m1(uzero, udiff, inc, vl);
                vuint32m1_t hi = __riscv_vmulhu_vx_u32m1(udiff_m, 0xAAAAAAABu, vl);
                vuint32m1_t q = __riscv_vsrl_vx_u32m1(hi, 1, vl);
                vint32m1_t q_i32 = __riscv_vreinterpret_v_u32m1_i32m1(q);
                vy = __riscv_vsub_vv_i32m1(vy, q_i32, vl);
            }

            __riscv_vse32_v_i32m1_m(active, (int32_t *)(output + base), vy, vl);

            vint32m1_t vy_masked = __riscv_vmerge_vvm_i32m1(vzero, vy, active, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, vy_masked, vl);
            vprev = __riscv_vmerge_vvm_i32m1(vprev, vy, active, vl);
        }

        vint32m1_t acc0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t redv = __riscv_vredsum_vs_i32m1_i32m1(vsum, acc0, vl);
        int32_t tmp[1];
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(tmp, redv, vl1);
        reduced += (int)tmp[0];

        lane_base += (int)vl;
    }

    return reduced;
}
