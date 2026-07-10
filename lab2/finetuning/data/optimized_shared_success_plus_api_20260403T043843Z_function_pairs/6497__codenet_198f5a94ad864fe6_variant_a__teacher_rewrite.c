/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6497
 * Dataset record id: teacher::codenet_198f5a94ad864fe6_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_198f5a94ad864fe6_variant_a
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
int reduce_strided_prime_signal(const int *input, int length, int stride, int *prime_prefix, int *signal_prefix) {
    if (!input || !prime_prefix || !signal_prefix || length <= 0 || stride <= 0) {
        return 0;
    }

    int running_prime_count = 0;
    int running_signal = 0;
    int out_idx = 0;

    for (int i = 0; i < length; i += stride) {
        int raw = *(input + i);
        unsigned int x = (raw < 0) ? (unsigned int)(-(raw + 1)) + 1u : (unsigned int)raw;

        int is_prime = 1;
        if (x < 2u) {
            is_prime = 0;
        } else if ((x & 1u) == 0u && x != 2u) {
            is_prime = 0;
        } else if (x > 2u) {
            for (unsigned int d = 3u; d <= x / d; d += 2u) {
                if (x % d == 0u) {
                    is_prime = 0;
                    break;
                }
            }
        }

        if (is_prime) {
            running_prime_count += 1;
            running_signal += raw;
        } else if ((out_idx & 1) == 0) {
            running_signal -= (int)(x % 7u);
        } else {
            running_signal += (int)(x & 3u);
        }

        prime_prefix[out_idx] = running_prime_count;
        signal_prefix[out_idx] = running_signal;
        out_idx += 1;
    }

    return out_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prime_signal(const int *input, int length, int stride, int *prime_prefix, int *signal_prefix)
{
    if (!input || !prime_prefix || !signal_prefix || length <= 0 || stride <= 0) {
        return 0;
    }

    int running_prime_count = 0;
    int running_signal = 0;
    int out_idx = 0;
    int count = (length - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (out_idx < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - out_idx));
        const int32_t *base = (const int32_t *)(input + (ptrdiff_t)out_idx * (ptrdiff_t)stride);
        vint32m1_t vraw = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vraw, 0, vl);
        vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vraw);
        vuint32m1_t vzero_u = __riscv_vmv_v_x_u32m1(0u, vl);
        vuint32m1_t sign = __riscv_vmerge_vxm_u32m1(vzero_u, 0xFFFFFFFFu, m_neg, vl);
        vuint32m1_t x = __riscv_vsub_vv_u32m1(__riscv_vxor_vv_u32m1(vu, sign, vl), sign, vl);

        vbool32_t m_ge2 = __riscv_vmsgeu_vx_u32m1_b32(x, 2u, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_u32m1_b32(x, 2u, vl);
        vuint32m1_t lsb = __riscv_vand_vx_u32m1(x, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(lsb, 0u, vl);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vl);
        vbool32_t m_ge3 = __riscv_vmsgeu_vx_u32m1_b32(x, 3u, vl);
        vbool32_t m_work = __riscv_vmand_mm_b32(m_ge3, m_odd, vl);

        for (uint32_t d = 3u;; d += 2u) {
            uint32_t dd = d * d;
            vbool32_t m_ge_dd = __riscv_vmsgeu_vx_u32m1_b32(x, dd, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_work, m_ge_dd, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }
            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(x, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_need, m_div0, vl);
            m_work = __riscv_vmand_mm_b32(m_work, __riscv_vmnot_m_b32(m_hit, vl), vl);
        }

        vbool32_t mprime = __riscv_vmor_mm_b32(m_eq2, m_work, vl);
        mprime = __riscv_vmand_mm_b32(mprime, m_ge2, vl);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vprime_inc = __riscv_vmerge_vxm_i32m1(vzero, 1, mprime, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vid, 1u, vl);
        unsigned int base_par = (unsigned int)(out_idx & 1);
        vbool32_t m_even_idx = __riscv_vmseq_vx_u32m1_b32(vpar, base_par, vl);

        vuint32m1_t vmod7 = __riscv_vremu_vx_u32m1(x, 7u, vl);
        vint32m1_t vmod7_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vmod7);
        vint32m1_t vneg_mod7 = __riscv_vsub_vv_i32m1(vzero, vmod7_i32, vl);
        vuint32m1_t vand3_u = __riscv_vand_vx_u32m1(x, 3u, vl);
        vint32m1_t vand3 = __riscv_vreinterpret_v_u32m1_i32m1(vand3_u);

        vint32m1_t vsignal_np = __riscv_vmerge_vvm_i32m1(vand3, vneg_mod7, m_even_idx, vl);
        vint32m1_t vsignal_inc = __riscv_vmerge_vvm_i32m1(vsignal_np, vraw, mprime, vl);

        vint32m1_t pscan = vprime_inc;
        vint32m1_t sscan = vsignal_inc;
        for (size_t shift = 1; shift < vl; shift <<= 1) {
            vint32m1_t slidp = __riscv_vslideup_vx_i32m1(vzero, pscan, shift, vl);
            pscan = __riscv_vadd_vv_i32m1(pscan, slidp, vl);
            vint32m1_t slids = __riscv_vslideup_vx_i32m1(vzero, sscan, shift, vl);
            sscan = __riscv_vadd_vv_i32m1(sscan, slids, vl);
        }

        vint32m1_t vprime_out = __riscv_vadd_vx_i32m1(pscan, running_prime_count, vl);
        vint32m1_t vsignal_out = __riscv_vadd_vx_i32m1(sscan, running_signal, vl);

        __riscv_vse32_v_i32m1(prime_prefix + out_idx, vprime_out, vl);
        __riscv_vse32_v_i32m1(signal_prefix + out_idx, vsignal_out, vl);

        running_prime_count = __riscv_vmv_x_s_i32m1_i32(
            __riscv_vslidedown_vx_i32m1(vprime_out, (size_t)(vl - 1), vl));
        running_signal = __riscv_vmv_x_s_i32m1_i32(
            __riscv_vslidedown_vx_i32m1(vsignal_out, (size_t)(vl - 1), vl));

        out_idx += (int)vl;
    }

    return out_idx;
}
