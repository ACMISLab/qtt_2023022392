/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3504
 * Dataset record id: teacher::codenet_85c520e955424d50_variant_a::grounded_direct_v1
 * sample_id: codenet_85c520e955424d50_variant_a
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
long long collatz_stride_reduce(const unsigned int *data, unsigned int *lengths, int n, int stride, unsigned int max_steps)
{
    int idx = 0;
    long long acc = 0;

    if (!data || !lengths || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    while (idx < n) {
        unsigned long long x = (unsigned long long)*(data + idx);
        unsigned int len = 0;

        if (x == 0ULL) {
            *(lengths + idx) = 0U;
            acc -= 1;
            idx += stride;
            continue;
        }

        while (x != 1ULL && len < max_steps) {
            if (x & 1ULL) {
                x = x * 3ULL + 1ULL;
            } else {
                x >>= 1;
            }
            len++;
        }

        *(lengths + idx) = len;
        if (x == 1ULL) {
            acc += (long long)len;
        } else {
            acc -= (long long)len;
        }

        idx += stride;
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long collatz_stride_reduce(const unsigned int *data, unsigned int *lengths, int n, int stride, unsigned int max_steps)
{
    if (!data || !lengths || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int idx = 0;
    int remaining = (n - 1) / stride + 1;
    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(uint32_t);

    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
    const int step = (int)vl;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl);

    while (remaining >= step) {
        vuint32m1_t vdata = __riscv_vlse32_v_u32m1((const uint32_t *)(data + idx), byte_stride, vl);
        vuint64m2_t x = __riscv_vzext_vf2_u64m2(vdata, vl);
        vuint32m1_t len = __riscv_vmv_v_x_u32m1(0, vl);

        vbool32_t m_x0 = __riscv_vmseq_vx_u64m2_b32(x, 0, vl);
        vbool32_t m_active = __riscv_vmsne_vx_u64m2_b32(x, 0, vl);

        vbool32_t m_xne1 = __riscv_vmsne_vx_u64m2_b32(x, 1, vl);
        vbool32_t m_lenlt = __riscv_vmsltu_vx_u32m1_b32(len, max_steps, vl);
        vbool32_t m_run = __riscv_vmand_mm_b32(m_active, m_xne1, vl);
        m_run = __riscv_vmand_mm_b32(m_run, m_lenlt, vl);

        while (__riscv_vcpop_m_b32(m_run, vl) != 0) {
            vuint64m2_t x_and1 = __riscv_vand_vx_u64m2(x, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_u64m2_b32(x_and1, 0, vl);
            m_odd = __riscv_vmand_mm_b32(m_run, m_odd, vl);
            vbool32_t m_even = __riscv_vmseq_vx_u64m2_b32(x_and1, 0, vl);
            m_even = __riscv_vmand_mm_b32(m_run, m_even, vl);

            x = __riscv_vsrl_vx_u64m2_m(m_even, x, 1, vl);
            x = __riscv_vmul_vx_u64m2_m(m_odd, x, 3, vl);
            x = __riscv_vadd_vx_u64m2_m(m_odd, x, 1, vl);

            len = __riscv_vadd_vx_u32m1_m(m_run, len, 1, vl);

            m_xne1 = __riscv_vmsne_vx_u64m2_b32(x, 1, vl);
            m_lenlt = __riscv_vmsltu_vx_u32m1_b32(len, max_steps, vl);
            m_run = __riscv_vmand_mm_b32(m_active, m_xne1, vl);
            m_run = __riscv_vmand_mm_b32(m_run, m_lenlt, vl);
        }

        __riscv_vsse32_v_u32m1((uint32_t *)(lengths + idx), byte_stride, len, vl);

        vuint64m2_t len64u = __riscv_vzext_vf2_u64m2(len, vl);
        vint64m2_t len64 = __riscv_vreinterpret_v_u64m2_i64m2(len64u);
        vint64m2_t contrib = __riscv_vneg_v_i64m2(len64, vl);

        vbool32_t m_eq1 = __riscv_vmseq_vx_u64m2_b32(x, 1, vl);
        vbool32_t m_reach1 = __riscv_vmand_mm_b32(m_eq1, m_active, vl);
        vint64m2_t two_len = __riscv_vadd_vv_i64m2(len64, len64, vl);
        contrib = __riscv_vadd_vv_i64m2_m(m_reach1, contrib, two_len, vl);
        contrib = __riscv_vadd_vx_i64m2_m(m_x0, contrib, -1, vl);

        vacc = __riscv_vadd_vv_i64m2(vacc, contrib, vl);

        idx += step * stride;
        remaining -= step;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl);
    int64_t tmp[1];
    __riscv_vse64_v_i64m1(tmp, vred, 1);
    long long acc = (long long)tmp[0];

    for (int t = 0, pos = idx; t < remaining; ++t, pos += stride) {
        unsigned long long x = (unsigned long long)*(data + pos);
        unsigned int len = 0;

        if (x == 0ULL) {
            *(lengths + pos) = 0U;
            acc -= 1;
            continue;
        }

        while (x != 1ULL && len < max_steps) {
            if (x & 1ULL) {
                x = x * 3ULL + 1ULL;
            } else {
                x >>= 1;
            }
            len++;
        }

        *(lengths + pos) = len;
        acc += (x == 1ULL) ? (long long)len : -(long long)len;
    }

    return acc;
}
