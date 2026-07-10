/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4667
 * Dataset record id: teacher::codenet_b4cb9bb66e06f4f3_variant_a::grounded_direct_v1
 * sample_id: codenet_b4cb9bb66e06f4f3_variant_a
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
int analyze_stride_primes(const int *data, int length, int stride, int *tag) {
    int reduction = 0;
    if (!data || !tag || length <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < length; ++i) {
        int value = data[i * stride];
        unsigned int mag = (unsigned int)(value < 0 ? -(long long)value : (long long)value);
        int is_prime = (mag >= 2U);

        for (unsigned int d = 2U; is_prime && d <= mag / d; ++d) {
            if (mag % d == 0U) {
                is_prime = 0;
            }
        }

        if (is_prime) {
            tag[i] = 1;
            reduction += value;
        } else {
            tag[i] = 0;
            if ((i & 1) == 0) {
                reduction -= (int)(mag & 1U);
            }
        }
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int analyze_stride_primes(const int *data, int length, int stride, int *tag)
{
    if (!data || !tag || length <= 0 || stride <= 0) {
        return 0;
    }

    long byte_stride = (long)stride * (long)sizeof(int);
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)length);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < length; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(length - i));
        vint32m1_t vdata = __riscv_vlse32_v_i32m1(data + (long)i * (long)stride, byte_stride, vl);

        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdata, 0, vl);
        vint32m1_t vneg = __riscv_vrsub_vx_i32m1(vdata, 0, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdata, vneg, m_neg, vl);
        vuint32m1_t vmag = __riscv_vreinterpret_v_i32m1_u32m1(vabs);

        vbool32_t m_gt1 = __riscv_vmsgtu_vx_u32m1_b32(vmag, 1u, vl);
        vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vmag, 1u, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vlsb, 0u, vl);
        vbool32_t m_is2 = __riscv_vmseq_vx_u32m1_b32(vmag, 2u, vl);

        vbool32_t m_valid_even = __riscv_vmand_mm_b32(m_gt1, m_even, vl);
        vbool32_t m_composite_even =
            __riscv_vmand_mm_b32(m_valid_even, __riscv_vmnot_m_b32(m_is2, vl), vl);
        vbool32_t m_odd = __riscv_vmand_mm_b32(m_gt1, __riscv_vmnot_m_b32(m_even, vl), vl);

        vbool32_t m_composite_odd =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vmv_v_x_u32m1(0u, vl), 1u, vl);

        for (uint32_t d = 3; ; d += 2) {
            vuint32m1_t vq = __riscv_vdivu_vx_u32m1(vmag, d, vl);
            vbool32_t m_ge = __riscv_vmsgeu_vx_u32m1_b32(vq, d, vl);
            vbool32_t m_active =
                __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
            vbool32_t m_check = __riscv_vmand_mm_b32(m_active, m_ge, vl);
            if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                break;
            }

            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vmag, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_u32m1_b32(vrem, 0u, vl);
            vbool32_t m_hit = __riscv_vmand_mm_b32(m_div0, m_check, vl);
            m_composite_odd = __riscv_vmor_mm_b32(m_composite_odd, m_hit, vl);
        }

        vbool32_t m_prime_odd =
            __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
        vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);

        vint32m1_t vtag = __riscv_vmv_v_x_i32m1(0, vl);
        vtag = __riscv_vmerge_vxm_i32m1(vtag, 1, m_prime, vl);
        __riscv_vse32_v_i32m1(tag + i, vtag, vl);

        const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        const vuint32m1_t vgi = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        const vbool32_t m_idx_even =
            __riscv_vmseq_vx_u32m1_b32(__riscv_vand_vx_u32m1(vgi, 1u, vl), 0u, vl);
        const vbool32_t m_nonprime_even =
            __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(m_prime, vl), m_idx_even, vl);

        vint32m1_t vcontrib = __riscv_vmv_v_x_i32m1(0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vdata, m_prime, vl);

        const vuint32m1_t vpar_u = __riscv_vand_vx_u32m1(vmag, 1u, vl);
        const vint32m1_t vpar = __riscv_vreinterpret_v_u32m1_i32m1(vpar_u);
        const vint32m1_t vpar_neg = __riscv_vrsub_vx_i32m1(vpar, 0, vl);
        vcontrib = __riscv_vmerge_vvm_i32m1(vcontrib, vpar_neg, m_nonprime_even, vl);

        vacc = __riscv_vadd_vv_i32m1(vacc, vcontrib, vl);

        i += (int)vl;
    }

    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
