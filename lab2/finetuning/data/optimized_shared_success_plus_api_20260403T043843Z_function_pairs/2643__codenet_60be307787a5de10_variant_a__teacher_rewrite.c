/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2643
 * Dataset record id: teacher::codenet_60be307787a5de10_variant_a::grounded_direct_v1
 * sample_id: codenet_60be307787a5de10_variant_a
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
unsigned long long reduce_stride_reverse_delta(const unsigned int *arr, int n, int stride, unsigned int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0)
    {
        return 0ULL;
    }

    int idx = 0;
    int step = 0;
    unsigned long long total = 0ULL;

    while (idx < n)
    {
        unsigned int v = *(arr + idx);
        unsigned int rev = 0U;
        unsigned int t = v;

        while (t > 0U)
        {
            rev = rev * 10U + (t % 10U);
            t /= 10U;
        }

        if (rev >= v)
        {
            unsigned int d = rev - v;
            if (d <= limit)
            {
                total += (unsigned long long)d;
            }
        }
        else
        {
            unsigned int d = v - rev;
            if (d <= limit && (step & 1) == 0)
            {
                total += (unsigned long long)(d * 2U);
            }
        }

        idx += stride;
        step += 1;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_stride_reverse_delta(const unsigned int *arr, int n, int stride, unsigned int limit)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    size_t count = (size_t)((n - 1) / stride + 1);
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(unsigned int);

    const uint32_t *base = (const uint32_t *)arr;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vlimit = __riscv_vmv_v_x_u32m1((uint32_t)limit, vl);
    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vl);

    for (size_t k = 0; k < count; k += vl) {
        size_t rem = count - k;
        vbool32_t m_active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);
        vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);

        const uint32_t *ptr = base + k * (size_t)stride;
        vuint32m1_t vx = __riscv_vlse32_v_u32m1_m(m_active, ptr, byte_stride, vl);
        vx = __riscv_vmerge_vvm_u32m1(vzero, vx, m_active, vl);

        vuint32m1_t vt = vx;
        vuint32m1_t vrev = __riscv_vmv_v_x_u32m1(0, vl);

        for (int iter = 0; iter < 10; ++iter) {
            vbool32_t m_t = __riscv_vmsne_vx_u32m1_b32(vt, 0, vl);
            vuint32m1_t digit = __riscv_vremu_vx_u32m1(vt, 10, vl);
            vuint32m1_t vrev_new = __riscv_vadd_vv_u32m1(__riscv_vmul_vx_u32m1(vrev, 10, vl), digit, vl);
            vrev = __riscv_vmerge_vvm_u32m1(vrev, vrev_new, m_t, vl);
            vt = __riscv_vdivu_vx_u32m1(vt, 10, vl);
        }

        vbool32_t m_rev_lt = __riscv_vmsltu_vv_u32m1_b32(vrev, vx, vl);
        vbool32_t m_rev_ge = __riscv_vmnot_m_b32(m_rev_lt, vl);

        vuint32m1_t vd1 = __riscv_vsub_vv_u32m1(vrev, vx, vl);
        vuint32m1_t vd2 = __riscv_vsub_vv_u32m1(vx, vrev, vl);

        vbool32_t m_lim_lt_d1 = __riscv_vmsltu_vv_u32m1_b32(vlimit, vd1, vl);
        vbool32_t m_d1_le = __riscv_vmnot_m_b32(m_lim_lt_d1, vl);
        vbool32_t m_lim_lt_d2 = __riscv_vmsltu_vv_u32m1_b32(vlimit, vd2, vl);
        vbool32_t m_d2_le = __riscv_vmnot_m_b32(m_lim_lt_d2, vl);

        vuint32m1_t vstep = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
        vuint32m1_t vstep_and1 = __riscv_vand_vx_u32m1(vstep, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_u32m1_b32(vstep_and1, 0, vl);

        vbool32_t m1 = __riscv_vmand_mm_b32(m_rev_ge, m_d1_le, vl);
        m1 = __riscv_vmand_mm_b32(m_active, m1, vl);

        vbool32_t m2 = __riscv_vmand_mm_b32(m_rev_lt, m_d2_le, vl);
        m2 = __riscv_vmand_mm_b32(m2, m_even, vl);
        m2 = __riscv_vmand_mm_b32(m_active, m2, vl);

        vuint32m1_t vcontrib1 = __riscv_vmerge_vvm_u32m1(vzero, vd1, m1, vl);

        vuint32m1_t vd2_twice = __riscv_vsll_vx_u32m1(vd2, 1, vl);
        vuint32m1_t vcontrib2 = __riscv_vmerge_vvm_u32m1(vzero, vd2_twice, m2, vl);
        vuint32m1_t vcontrib = __riscv_vadd_vv_u32m1(vcontrib1, vcontrib2, vl);

        vuint64m2_t vcontrib64 = __riscv_vwaddu_vx_u64m2(vcontrib, 0, vl);
        vacc = __riscv_vadd_vv_u64m2(vacc, vcontrib64, vl);
    }

    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0ULL, vl);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero64, vl);
    return (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vsum);
}
