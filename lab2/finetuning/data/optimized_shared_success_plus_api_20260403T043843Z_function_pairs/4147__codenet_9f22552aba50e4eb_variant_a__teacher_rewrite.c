/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4147
 * Dataset record id: teacher::codenet_9f22552aba50e4eb_variant_a::grounded_direct_v1
 * sample_id: codenet_9f22552aba50e4eb_variant_a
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
unsigned long long reduce_abundant_gaps(const unsigned int *arr, unsigned int n, unsigned int step, unsigned int *flags) {
    unsigned long long gap_sum = 0;
    if (arr == 0 || flags == 0 || step == 0) {
        return 0;
    }

    for (unsigned int i = 0; i < n; i += step) {
        unsigned int x = *(arr + i);
        unsigned int proper_sum = 0;

        for (unsigned int d = 1; d <= x / 2; ++d) {
            if (x % d == 0) {
                proper_sum += d;
            }
        }

        if (proper_sum >= x) {
            flags[i] = 1u;
            gap_sum += (unsigned long long)(proper_sum - x);
        } else {
            flags[i] = 0u;
            gap_sum += (unsigned long long)(x - proper_sum);
        }
    }

    return gap_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_abundant_gaps(const unsigned int *arr, unsigned int n, unsigned int step, unsigned int *flags)
{
    if (arr == 0 || flags == 0 || step == 0) {
        return 0ULL;
    }

    const ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(unsigned int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vlmax);

    unsigned int i = 0;
    while (i < n) {
        unsigned int rem = n - i;
        size_t remaining = (size_t)(((unsigned long long)rem + (unsigned long long)step - 1ULL) / (unsigned long long)step);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vuint32m1_t vx = __riscv_vlse32_v_u32m1(arr + i, byte_stride, vl);

        vuint32m1_t vsum = __riscv_vmv_v_x_u32m1(0U, vl);
        vbool32_t active = __riscv_vmsgtu_vx_u32m1_b32(vx, 1U, vl);
        vsum = __riscv_vmerge_vxm_u32m1(vsum, 1U, active, vl);

        for (unsigned int d = 2U;; ++d) {
            vuint32m1_t vq = __riscv_vdivu_vx_u32m1(vx, d, vl);
            vbool32_t m_qge_d = __riscv_vmsgeu_vx_u32m1_b32(vq, d, vl);
            vbool32_t m_iter = __riscv_vmand_mm_b32(active, m_qge_d, vl);

            if (__riscv_vcpop_m_b32(m_iter, vl) == 0) {
                break;
            }

            vuint32m1_t vrem = __riscv_vremu_vx_u32m1(vx, d, vl);
            vbool32_t m_div = __riscv_vmseq_vx_u32m1_b32(vrem, 0U, vl);
            m_div = __riscv_vmand_mm_b32(m_div, m_iter, vl);

            if (__riscv_vcpop_m_b32(m_div, vl) != 0) {
                vuint32m1_t sum_plus_d = __riscv_vadd_vx_u32m1(vsum, d, vl);
                vsum = __riscv_vmerge_vvm_u32m1(vsum, sum_plus_d, m_div, vl);

                vbool32_t m_qne = __riscv_vmsne_vx_u32m1_b32(vq, d, vl);
                vbool32_t m_add_q = __riscv_vmand_mm_b32(m_div, m_qne, vl);
                vuint32m1_t sum_plus_q = __riscv_vadd_vv_u32m1(vsum, vq, vl);
                vsum = __riscv_vmerge_vvm_u32m1(vsum, sum_plus_q, m_add_q, vl);
            }

            active = m_iter;
        }

        vbool32_t m_ge = __riscv_vmsgeu_vv_u32m1_b32(vsum, vx, vl);

        vuint32m1_t vflags = __riscv_vmv_v_x_u32m1(0U, vl);
        vflags = __riscv_vmerge_vxm_u32m1(vflags, 1U, m_ge, vl);
        __riscv_vsse32_v_u32m1(flags + i, byte_stride, vflags, vl);

        vuint32m1_t diff_ge = __riscv_vsub_vv_u32m1(vsum, vx, vl);
        vuint32m1_t diff_lt = __riscv_vsub_vv_u32m1(vx, vsum, vl);
        vuint32m1_t gap = __riscv_vmerge_vvm_u32m1(diff_lt, diff_ge, m_ge, vl);

        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1(0U, vl);
        vuint64m2_t gap64 = __riscv_vwaddu_vv_u64m2(gap, vzero32, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, gap64, vl);

        i = (unsigned int)((unsigned long long)i + (unsigned long long)vl * (unsigned long long)step);
    }

    size_t vl1_64 = __riscv_vsetvl_e64m1((size_t)1);
    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0ULL, vl1_64);
    vuint64m1_t vsum64 = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero64, vlmax);
    unsigned long out = 0UL;
    __riscv_vse64_v_u64m1(&out, vsum64, vl1_64);
    return (unsigned long long)out;
}
