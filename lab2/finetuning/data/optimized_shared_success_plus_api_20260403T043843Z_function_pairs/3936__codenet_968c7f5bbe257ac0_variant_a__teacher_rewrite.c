/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3936
 * Dataset record id: teacher::codenet_968c7f5bbe257ac0_variant_a::grounded_direct_v1
 * sample_id: codenet_968c7f5bbe257ac0_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
unsigned long long factor_minus_one_batch(const unsigned int *input, int count, int stride,
                                          unsigned int *odd_part, unsigned int *two_power,
                                          unsigned int min_exp, unsigned int *selected_count) {
    if (count <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0ULL;
    }

    int i = 0;
    unsigned int picked = 0;
    unsigned long long reduction = 0ULL;

    while (i < count) {
        unsigned int x = input[i * stride];
        unsigned int d = 0;
        unsigned int r = 0;

        if (x > 1U) {
            d = x - 1U;
            while ((d % 2U) == 0U) {
                d /= 2U;
                r++;
            }
        }

        odd_part[i] = d;
        two_power[i] = r;

        if (r >= min_exp && (d & 1U)) {
            picked++;
            reduction += (unsigned long long)d * (unsigned long long)(r + 1U);
        } else {
            reduction += (unsigned long long)d + (unsigned long long)r;
        }

        i++;
    }

    if (selected_count != 0) {
        *selected_count = picked;
    }
    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long factor_minus_one_batch(const unsigned int *input, int count, int stride, unsigned int *odd_part, unsigned int *two_power, unsigned int min_exp, unsigned int *selected_count)
{
    if (count <= 0 || stride <= 0) {
        if (selected_count != 0) {
            *selected_count = 0;
        }
        return 0ULL;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint64m2_t vred_acc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);
    vuint32m1_t vpicked_acc = __riscv_vmv_v_x_u32m1(0U, vlmax);

    int i = 0;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
        const unsigned int *base = input + (ptrdiff_t)i * (ptrdiff_t)stride;
        vuint32m1_t vx = __riscv_vlse32_v_u32m1(base, byte_stride, vl);

        vbool32_t m_le1 = __riscv_vmsleu_vx_u32m1_b32(vx, 1U, vl);
        vuint32m1_t d = __riscv_vsub_vx_u32m1(vx, 1U, vl);
        d = __riscv_vmerge_vxm_u32m1(d, 0U, m_le1, vl);

        vuint32m1_t r = __riscv_vmv_v_x_u32m1(0U, vl);
        while (1) {
            vbool32_t m_d_nz = __riscv_vmsgtu_vx_u32m1_b32(d, 0U, vl);
            vuint32m1_t d_and1 = __riscv_vand_vx_u32m1(d, 1U, vl);
            vbool32_t m_lsb0 = __riscv_vmseq_vx_u32m1_b32(d_and1, 0U, vl);
            vbool32_t m_even = __riscv_vmand_mm_b32(m_d_nz, m_lsb0, vl);

            if (__riscv_vcpop_m_b32(m_even, vl) == 0) {
                break;
            }

            vuint32m1_t d_shift = __riscv_vsrl_vx_u32m1(d, 1U, vl);
            d = __riscv_vmerge_vvm_u32m1(d, d_shift, m_even, vl);
            vuint32m1_t r_inc = __riscv_vadd_vx_u32m1(r, 1U, vl);
            r = __riscv_vmerge_vvm_u32m1(r, r_inc, m_even, vl);
        }

        __riscv_vse32_v_u32m1(odd_part + i, d, vl);
        __riscv_vse32_v_u32m1(two_power + i, r, vl);

        vuint32m1_t d_and1 = __riscv_vand_vx_u32m1(d, 1U, vl);
        vbool32_t m_d_odd = __riscv_vmsne_vx_u32m1_b32(d_and1, 0U, vl);
        vbool32_t m_r_ge = __riscv_vmsgeu_vx_u32m1_b32(r, min_exp, vl);
        vbool32_t m_pick = __riscv_vmand_mm_b32(m_d_odd, m_r_ge, vl);

        vuint32m1_t r_plus1 = __riscv_vadd_vx_u32m1(r, 1U, vl);
        vuint64m2_t term_true = __riscv_vwmulu_vv_u64m2(d, r_plus1, vl);
        vuint64m2_t term_false = __riscv_vwaddu_vv_u64m2(d, r, vl);
        vuint64m2_t term = __riscv_vmerge_vvm_u64m2(term_false, term_true, m_pick, vl);
        vred_acc = __riscv_vadd_vv_u64m2(vred_acc, term, vl);

        vuint32m1_t picked_inc = __riscv_vadd_vx_u32m1(vpicked_acc, 1U, vl);
        vpicked_acc = __riscv_vmerge_vvm_u32m1(vpicked_acc, picked_inc, m_pick, vl);

        i += (int)vl;
    }

    size_t vl1_64 = __riscv_vsetvl_e64m1((size_t)1);
    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0UL, vl1_64);
    vuint64m1_t vred_sum = __riscv_vredsum_vs_u64m2_u64m1(vred_acc, vzero64, vlmax);
    unsigned long reduction = 0UL;
    __riscv_vse64_v_u64m1(&reduction, vred_sum, vl1_64);

    vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0U, vlmax);
    vuint32m1_t vpicked_sum = __riscv_vredsum_vs_u32m1_u32m1(vpicked_acc, vzero32, vlmax);
    unsigned int picked = 0U;
    __riscv_vse32_v_u32m1(&picked, vpicked_sum, 1);

    if (selected_count != 0) {
        *selected_count = picked;
    }

    return (unsigned long long)reduction;
}
