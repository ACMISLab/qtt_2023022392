/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2657
 * Dataset record id: teacher::codenet_61879cf6c274ce8c_variant_a::grounded_direct_v1
 * sample_id: codenet_61879cf6c274ce8c_variant_a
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
int stride_digit_transition_prefix(const int *input, int n, int stride, int *prefix_out)
{
    if (input == 0 || prefix_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        long long raw = input[i * stride];
        if (raw < 0) {
            raw = -raw;
        }
        unsigned int value = (unsigned int)raw;

        unsigned int div = 1u;
        for (; value / div >= 10u; div *= 10u) {
        }

        int prev = -1;
        int local = 0;
        for (; div > 0u; div /= 10u) {
            int digit = (int)(value / div);
            value %= div;

            if (prev >= 0) {
                int diff = digit - prev;
                if (diff < 0) {
                    diff = -diff;
                }
                if (diff & 1) {
                    local += diff;
                } else {
                    local -= diff;
                }
            } else {
                local = digit;
            }
            prev = digit;
        }

        if (local > 0) {
            running += local;
        } else {
            running += local / 2;
        }
        prefix_out[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int stride_digit_transition_prefix(const int *input, int n, int stride, int *prefix_out)
{
    if (input == 0 || prefix_out == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    uint32_t running = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ) {
        const size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vraw = __riscv_vlse32_v_u32m1((const uint32_t *)(input + (ptrdiff_t)i * (ptrdiff_t)stride), byte_stride, vl);

        vuint32m1_t sign = __riscv_vsrl_vx_u32m1(vraw, 31, vl);
        vbool32_t neg_mask = __riscv_vmsne_vx_u32m1_b32(sign, 0, vl);
        vuint32m1_t vabs = __riscv_vmerge_vvm_u32m1(vraw, __riscv_vrsub_vx_u32m1(vraw, 0, vl), neg_mask, vl);

        vuint32m1_t div = __riscv_vmv_v_x_u32m1(1u, vl);
        {
            const uint32_t thresholds[9] = {
                10u, 100u, 1000u, 10000u, 100000u, 1000000u, 10000000u, 100000000u, 1000000000u
            };
            for (int t = 0; t < 9; ++t) {
                vbool32_t ge = __riscv_vmsgeu_vx_u32m1_b32(vabs, thresholds[t], vl);
                div = __riscv_vmerge_vvm_u32m1(div, __riscv_vmv_v_x_u32m1(thresholds[t], vl), ge, vl);
            }
        }

        vuint32m1_t value = vabs;
        vuint32m1_t prev = __riscv_vmv_v_x_u32m1(0xFFFFFFFFu, vl);
        vuint32m1_t local = __riscv_vmv_v_x_u32m1(0u, vl);

        for (int step = 0; step < 10; ++step) {
            vbool32_t active = __riscv_vmsne_vx_u32m1_b32(div, 0u, vl);

            vbool32_t div_zero = __riscv_vmseq_vx_u32m1_b32(div, 0u, vl);
            vuint32m1_t safe_div = __riscv_vmerge_vvm_u32m1(div, __riscv_vmv_v_x_u32m1(1u, vl), div_zero, vl);

            vuint32m1_t digit = __riscv_vdivu_vv_u32m1(value, safe_div, vl);
            value = __riscv_vremu_vv_u32m1(value, safe_div, vl);

            vbool32_t prev_is_sentinel = __riscv_vmseq_vx_u32m1_b32(prev, 0xFFFFFFFFu, vl);
            vbool32_t first = __riscv_vmand_mm_b32(active, prev_is_sentinel, vl);
            vbool32_t cont = __riscv_vmand_mm_b32(active, __riscv_vmnot_m_b32(prev_is_sentinel, vl), vl);

            local = __riscv_vmerge_vvm_u32m1(local, digit, first, vl);

            vuint32m1_t vmax = __riscv_vmaxu_vv_u32m1(digit, prev, vl);
            vuint32m1_t vmin = __riscv_vminu_vv_u32m1(digit, prev, vl);
            vuint32m1_t diff = __riscv_vsub_vv_u32m1(vmax, vmin, vl);

            vbool32_t diff_odd = __riscv_vmsne_vx_u32m1_b32(__riscv_vand_vx_u32m1(diff, 1u, vl), 0u, vl);
            vuint32m1_t local_plus = __riscv_vadd_vv_u32m1(local, diff, vl);
            vuint32m1_t local_minus = __riscv_vsub_vv_u32m1(local, diff, vl);
            vuint32m1_t local_new = __riscv_vmerge_vvm_u32m1(local_minus, local_plus, diff_odd, vl);
            local = __riscv_vmerge_vvm_u32m1(local, local_new, cont, vl);

            prev = __riscv_vmerge_vvm_u32m1(prev, digit, active, vl);
            div = __riscv_vdivu_vx_u32m1(div, 10u, vl);
        }

        sign = __riscv_vsrl_vx_u32m1(local, 31, vl);
        vbool32_t pos_mask = __riscv_vmand_mm_b32(__riscv_vmseq_vx_u32m1_b32(sign, 0u, vl),
                                                  __riscv_vmsne_vx_u32m1_b32(local, 0u, vl),
                                                  vl);

        vuint32m1_t shifted = __riscv_vsrl_vx_u32m1(local, 1, vl);
        vuint32m1_t sign_msb = __riscv_vsll_vx_u32m1(sign, 31, vl);
        vuint32m1_t div2 = __riscv_vadd_vv_u32m1(__riscv_vor_vv_u32m1(shifted, sign_msb, vl),
                                                 __riscv_vand_vv_u32m1(sign, __riscv_vand_vx_u32m1(local, 1u, vl), vl),
                                                 vl);

        vuint32m1_t delta = __riscv_vmerge_vvm_u32m1(div2, local, pos_mask, vl);

        vuint32m1_t scan = delta;
        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
        for (size_t offset = 1; offset < vl; offset <<= 1) {
            vuint32m1_t up = __riscv_vslideup_vx_u32m1(vzero, scan, offset, vl);
            scan = __riscv_vadd_vv_u32m1(scan, up, vl);
        }

        vuint32m1_t prefix = __riscv_vadd_vx_u32m1(scan, running, vl);
        __riscv_vse32_v_u32m1((uint32_t *)(prefix_out + i), prefix, vl);

        running = __riscv_vmv_x_s_u32m1_u32(__riscv_vslidedown_vx_u32m1(prefix, vl - 1, vl));
        i += (int)vl;
    }

    return (int)running;
}
