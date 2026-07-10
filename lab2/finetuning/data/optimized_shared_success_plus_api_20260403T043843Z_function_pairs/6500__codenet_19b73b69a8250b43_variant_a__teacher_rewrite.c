/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6500
 * Dataset record id: teacher::codenet_19b73b69a8250b43_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_19b73b69a8250b43_variant_a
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
int compress_strided_digit_score(const int *src, int length, int stride, int pivot, int *dst)
{
    if (src == 0 || dst == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int idx = 0;
    int out = 0;
    int score = 0;

    while (idx < length) {
        int v = src[idx];
        unsigned int mag = (unsigned int)v;
        if (v < 0) {
            mag = 0u - mag;
        }

        int digits = 1;
        while (mag >= 10u) {
            mag /= 10u;
            digits++;
        }

        int adjusted = v;
        if (digits >= pivot) {
            adjusted -= digits;
        } else {
            adjusted += digits;
        }

        dst[out] = adjusted;
        if ((adjusted & 1) == 0) {
            score += adjusted;
        } else {
            score -= adjusted;
        }

        out++;
        idx += stride;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compress_strided_digit_score(const int *src, int length, int stride, int pivot, int *dst)
{
    if (src == 0 || dst == 0 || length <= 0 || stride <= 0) {
        return 0;
    }

    int count = 1 + (length - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int done = 0; done < count;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
        const int32_t *base = (const int32_t *)(src + (ptrdiff_t)done * (ptrdiff_t)stride);
        vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vs, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vs);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t sign = __riscv_vmerge_vxm_u32m1(vzero_u, 0xFFFFFFFFu, m_neg, vl);
        vuint32m1_t vmag = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vu, sign, vl), sign, vl);

        vuint32m1_t vdigits_u = __riscv_vmv_v_x_u32m1(1u, vl);
        vbool32_t m_ge;
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 10000000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 100000000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);
        m_ge = __riscv_vmsgeu_vx_u32m1_b32(vmag, 1000000000u, vl);
        vdigits_u = __riscv_vadd_vx_u32m1_m(m_ge, vdigits_u, 1u, vl);

        vint32m1_t vdigits = __riscv_vreinterpret_v_u32m1_i32m1(vdigits_u);
        vbool32_t m_piv = __riscv_vmsge_vx_i32m1_b32(vdigits, pivot, vl);
        vint32m1_t vadd = __riscv_vadd_vv_i32m1(vs, vdigits, vl);
        vint32m1_t vsub = __riscv_vsub_vv_i32m1(vs, vdigits, vl);
        vint32m1_t vadj = __riscv_vmerge_vvm_i32m1(vadd, vsub, m_piv, vl);

        __riscv_vse32_v_i32m1(dst + done, vadj, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t lsb = __riscv_vand_vx_i32m1(vadj, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(lsb, 0, vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vadj, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(vadj, vneg, m_odd, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        done += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
