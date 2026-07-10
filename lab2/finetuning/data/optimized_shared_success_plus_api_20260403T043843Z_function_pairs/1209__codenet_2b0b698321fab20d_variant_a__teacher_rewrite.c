/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1209
 * Dataset record id: teacher::codenet_2b0b698321fab20d_variant_a::grounded_direct_v1
 * sample_id: codenet_2b0b698321fab20d_variant_a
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
long long stride_factor_adjust_reduce(int *arr, int length, int stride, int min_value) {
    long long reduced_sum = 0;
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    while (idx < length) {
        int original = arr[idx];
        int x = original < 0 ? -original : original;
        int adjusted = x;
        int d = 2;

        while ((long long)d * (long long)d <= x) {
            if (x % d == 0) {
                adjusted -= adjusted / d;
                while (x % d == 0) {
                    x /= d;
                }
            }
            d += 1;
        }

        if (x > 1) {
            adjusted -= adjusted / x;
        }

        if (original < 0) {
            adjusted = -adjusted;
        }

        if (adjusted < min_value) {
            arr[idx] = min_value;
        } else {
            arr[idx] = adjusted;
        }

        reduced_sum += arr[idx];
        idx += stride;
    }

    return reduced_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_factor_adjust_reduce(int *arr, int length, int stride, int min_value)
{
    if (arr == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int total = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int processed = 0;
    while (processed < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - processed));
        int *base = arr + (ptrdiff_t)processed * (ptrdiff_t)stride;

        vint32m1_t vorig = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);

        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vorig, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vorig, vl);
        vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vorig, vneg, mneg, vl);

        vuint32m1_t rem = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);
        vuint32m1_t phi = rem;
        vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(rem, 1u, vl);

        for (uint32_t d = 2u;; ++d) {
            uint64_t dsq64 = (uint64_t)d * (uint64_t)d;
            if (dsq64 > 0xFFFFFFFFull) {
                break;
            }

            uint32_t dsq = (uint32_t)dsq64;
            vbool32_t m_cont = __riscv_vmsgeu_vx_u32m1_b32(rem, dsq, vl);
            m_cont = __riscv_vmand_mm_b32(m_cont, m_gt1, vl);
            if (__riscv_vcpop_m_b32(m_cont, vl) == 0) {
                break;
            }

            vuint32m1_t vmod = __riscv_vremu_vx_u32m1(rem, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(vmod, 0u, vl);
            m_div = __riscv_vmand_mm_b32(m_div, m_cont, vl);

            if (__riscv_vcpop_m_b32(m_div, vl) != 0) {
                vuint32m1_t phi_div = __riscv_vdivu_vx_u32m1(phi, d, vl);
                vuint32m1_t phi_sub = __riscv_vsub_vv_u32m1(phi, phi_div, vl);
                phi = __riscv_vmerge_vvm_u32m1(phi, phi_sub, m_div, vl);

                for (;;) {
                    vuint32m1_t vmod2 = __riscv_vremu_vx_u32m1(rem, d, vl);
                    vbool32_t m_more = __riscv_vmseq_vx_u32m1_b32(vmod2, 0u, vl);
                    m_more = __riscv_vmand_mm_b32(m_more, m_div, vl);
                    if (__riscv_vcpop_m_b32(m_more, vl) == 0) {
                        break;
                    }
                    vuint32m1_t rem_div = __riscv_vdivu_vx_u32m1(rem, d, vl);
                    rem = __riscv_vmerge_vvm_u32m1(rem, rem_div, m_more, vl);
                }
            }
        }

        vbool32_t m_rem = __riscv_vmsgtu_vx_u32m1_b32(rem, 1u, vl);
        if (__riscv_vcpop_m_b32(m_rem, vl) != 0) {
            vuint32m1_t rem_safe =
                __riscv_vmerge_vxm_u32m1(rem, 1u, __riscv_vmnot_m_b32(m_rem, vl), vl);
            vuint32m1_t phi_div = __riscv_vdivu_vv_u32m1(phi, rem_safe, vl);
            vuint32m1_t phi_sub = __riscv_vsub_vv_u32m1(phi, phi_div, vl);
            phi = __riscv_vmerge_vvm_u32m1(phi, phi_sub, m_rem, vl);
        }

        vint32m1_t vout = __riscv_vreinterpret_v_u32m1_i32m1(phi);
        vint32m1_t vout_neg = __riscv_vneg_v_i32m1(vout, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vout_neg, mneg, vl);
        vout = __riscv_vmax_vx_i32m1(vout, min_value, vl);

        __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, vout, vl);

        vint64m2_t vout64 = __riscv_vsext_vf2_i64m2(vout, vl);
        vsum_acc = __riscv_vadd_vv_i64m2(vsum_acc, vout64, vl);

        processed += (int)vl;
    }

    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, vzero64, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
