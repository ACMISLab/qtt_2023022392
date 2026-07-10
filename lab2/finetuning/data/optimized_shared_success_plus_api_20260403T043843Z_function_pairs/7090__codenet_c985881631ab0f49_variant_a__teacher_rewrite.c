/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7090
 * Dataset record id: teacher::codenet_c985881631ab0f49_variant_a::grounded_direct_v1
 * sample_id: codenet_c985881631ab0f49_variant_a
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
int fission_binomial_stride_gate(const int *src, int *dst, int length, int stride, int order, int gate) {
    if (src == 0 || dst == 0 || length <= 0 || stride <= 0 || order < 0) {
        return 0;
    }

    int span = order * stride;
    if (span >= length) {
        return 0;
    }

    int accepted = 0;
    for (int base = 0; base + span < length; ++base) {
        const int *p = src + base;
        long long coeff = 1;
        long long coeff_sum = 0;
        long long weighted_sum = 0;

        for (int k = 0; k <= order; ++k) {
            weighted_sum += coeff * (long long)p[k * stride];
            coeff_sum += coeff;
            if (k < order) {
                coeff = (coeff * (order - k)) / (k + 1);
            }
        }

        int smoothed = (int)((weighted_sum + coeff_sum / 2) / coeff_sum);
        if (smoothed >= gate) {
            dst[base] = smoothed;
            ++accepted;
        } else {
            dst[base] = gate - smoothed;
        }
    }

    return accepted;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fission_binomial_stride_gate(const int *src, int *dst, int length, int stride, int order, int gate)
{
    if (src == 0 || dst == 0 || length <= 0 || stride <= 0 || order < 0) {
        return 0;
    }

    int span = order * stride;
    if (span >= length) {
        return 0;
    }

    int count = length - span;
    int accepted = 0;

    uintptr_t src_begin = (uintptr_t)(const void *)src;
    uintptr_t src_end = src_begin + (uintptr_t)length * (uintptr_t)sizeof(int);
    uintptr_t dst_begin = (uintptr_t)(const void *)dst;
    uintptr_t dst_end = dst_begin + (uintptr_t)count * (uintptr_t)sizeof(int);

    if ((dst_begin < src_end) && (src_begin < dst_end)) {
        for (int base = 0; base < count; ++base) {
            const int *p = src + base;
            long long coeff = 1;
            long long coeff_sum = 0;
            long long weighted_sum = 0;

            for (int k = 0; k <= order; ++k) {
                weighted_sum += coeff * (long long)p[k * stride];
                coeff_sum += coeff;
                if (k < order) {
                    coeff = (coeff * (order - k)) / (k + 1);
                }
            }

            int smoothed = (int)((weighted_sum + coeff_sum / 2) / coeff_sum);
            if (smoothed >= gate) {
                dst[base] = smoothed;
                ++accepted;
            } else {
                dst[base] = gate - smoothed;
            }
        }
        return accepted;
    }

    if (order > 30) {
        for (int base = 0; base < count; ++base) {
            const int *p = src + base;
            long long coeff = 1;
            long long coeff_sum = 0;
            long long weighted_sum = 0;

            for (int k = 0; k <= order; ++k) {
                weighted_sum += coeff * (long long)p[k * stride];
                coeff_sum += coeff;
                if (k < order) {
                    coeff = (coeff * (order - k)) / (k + 1);
                }
            }

            int smoothed = (int)((weighted_sum + coeff_sum / 2) / coeff_sum);
            if (smoothed >= gate) {
                dst[base] = smoothed;
                ++accepted;
            } else {
                dst[base] = gate - smoothed;
            }
        }
        return accepted;
    }

    long long coeff_sum = 1LL << order;
    long long half = (order == 0) ? 0 : (coeff_sum >> 1);
    long long coeff = 1;

    for (int i = 0; i < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);

        coeff = 1;
        for (int k = 0; k <= order; ++k) {
            vint32m1_t vs = __riscv_vle32_v_i32m1(src + i + k * stride, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int)coeff, vs, vl);
            if (k < order) {
                coeff = (coeff * (order - k)) / (k + 1);
            }
        }

        vint64m2_t t64 = __riscv_vadd_vx_i64m2(acc, half, vl);
        vint64m2_t q64;
        if (order == 0) {
            q64 = t64;
        } else {
            q64 = __riscv_vsra_vx_i64m2(t64, order, vl);
            vint64m2_t rem = __riscv_vand_vx_i64m2(t64, coeff_sum - 1, vl);
            vbool32_t mneg = __riscv_vmslt_vx_i64m2_b32(t64, 0, vl);
            vbool32_t mrem = __riscv_vmsne_vx_i64m2_b32(rem, 0, vl);
            vbool32_t madj = __riscv_vmand_mm_b32(mneg, mrem, vl);
            vint64m2_t qplus = __riscv_vadd_vx_i64m2(q64, 1, vl);
            q64 = __riscv_vmerge_vvm_i64m2(q64, qplus, madj, vl);
        }

        vint32m1_t smoothed = __riscv_vnsra_wx_i32m1(q64, 0, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(smoothed, gate, vl);

        vint32m1_t vgate = __riscv_vmv_v_x_i32m1(gate, vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vgate, smoothed, vl);
        vint32m1_t vout = __riscv_vmerge_vvm_i32m1(smoothed, vdiff, mlt, vl);

        accepted += (int)(vl - __riscv_vcpop_m_b32(mlt, vl));
        __riscv_vse32_v_i32m1(dst + i, vout, vl);
        i += (int)vl;
    }

    return accepted;
}
