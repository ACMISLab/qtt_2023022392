/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2647
 * Dataset record id: teacher::codenet_60d46111c28a5204_variant_a::grounded_direct_v1
 * sample_id: codenet_60d46111c28a5204_variant_a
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
unsigned long long reduce_strided_prime_mix(const int *arr, long n, long stride) {
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    unsigned long long acc = 1ULL;

    for (long i = 0; i < n; i += stride) {
        int v = *(arr + i);
        if (v < 2) {
            continue;
        }

        if ((v & 1) == 0) {
            if (v == 2) {
                acc += (unsigned long long)(i + 2);
            }
            continue;
        }

        int prime = 1;
        for (int d = 3; (long long)d * (long long)d <= (long long)v; d += 2) {
            if (v % d == 0) {
                prime = 0;
                break;
            }
        }

        if (prime) {
            acc += (unsigned long long)v;
        } else if (((i / stride) & 1L) == 0) {
            acc += (unsigned long long)(v & 7);
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
unsigned long long reduce_strided_prime_mix(const int *arr, long n, long stride)
{
    if (arr == 0 || n <= 0 || stride <= 0) {
        return 0ULL;
    }

    long total = (n - 1) / stride + 1;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vbool32_t m_all = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)vl, vl);

    vuint64m2_t vacc = __riscv_vmv_v_x_u64m2(0ULL, vl);

    for (long k = 0; k < total; k += (long)vl) {
        size_t rem = (size_t)(total - k);
        vbool32_t m_active = (rem >= vl) ? m_all : __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

        const int32_t *ptr_i = (const int32_t *)(arr + k * stride);
        const uint32_t *ptr_u = (const uint32_t *)(arr + k * stride);
        vint32m1_t v = __riscv_vlse32_v_i32m1_m(m_active, ptr_i, byte_stride, vl);
        vuint32m1_t vu = __riscv_vlse32_v_u32m1_m(m_active, ptr_u, byte_stride, vl);

        vbool32_t m_lt2 = __riscv_vmslt_vx_i32m1_b32(v, 2, vl);
        vbool32_t m_ge2 = __riscv_vmnot_m_b32(m_lt2, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(v, 1, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(v_and1, 0, vl);
        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);

        vbool32_t m_prime = __riscv_vmand_mm_b32(m_active, m_ge2, vl);
        m_prime = __riscv_vmand_mm_b32(m_prime, m_odd, vl);

        for (int d = 3; d <= 46340; d += 2) {
            int d2 = d * d;
            vbool32_t m_small = __riscv_vmslt_vx_i32m1_b32(v, d2, vl);
            vbool32_t m_ge_d2 = __riscv_vmnot_m_b32(m_small, vl);
            vbool32_t m_need = __riscv_vmand_mm_b32(m_prime, m_ge_d2, vl);
            if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_div = __riscv_vmand_mm_b32(m_div0, m_need, vl);
            vbool32_t m_not_div = __riscv_vmnot_m_b32(m_div, vl);
            m_prime = __riscv_vmand_mm_b32(m_prime, m_not_div, vl);
        }

        vbool32_t m_eq2_active = __riscv_vmand_mm_b32(m_active, m_eq2, vl);

        vbool32_t m_not_prime = __riscv_vmnot_m_b32(m_prime, vl);
        vbool32_t m_comp = __riscv_vmand_mm_b32(m_active, m_ge2, vl);
        m_comp = __riscv_vmand_mm_b32(m_comp, m_odd, vl);
        m_comp = __riscv_vmand_mm_b32(m_comp, m_not_prime, vl);

        vuint32m1_t lane_par = __riscv_vand_vx_u32m1(vid, 1, vl);
        uint32_t k_par = (uint32_t)((unsigned long long)k & 1ULL);
        vbool32_t m_even_idx = __riscv_vmseq_vx_u32m1_b32(lane_par, k_par, vl);
        vbool32_t m_comp_even = __riscv_vmand_mm_b32(m_comp, m_even_idx, vl);

        vuint64m2_t vk64 = __riscv_vmv_v_x_u64m2((uint64_t)k, vl);
        vuint64m2_t vid64 = __riscv_vwaddu_vx_u64m2(vid, 0, vl);
        vuint64m2_t vlog = __riscv_vadd_vv_u64m2(vk64, vid64, vl);
        vuint64m2_t vindex = __riscv_vmul_vx_u64m2(vlog, (uint64_t)stride, vl);
        vuint64m2_t vindex_plus2 = __riscv_vadd_vx_u64m2(vindex, 2ULL, vl);

        vuint64m2_t vval_u64 = __riscv_vwaddu_vx_u64m2(vu, 0, vl);
        vuint64m2_t vlow_u64 = __riscv_vwaddu_vx_u64m2(__riscv_vand_vx_u32m1(vu, 7, vl), 0, vl);

        vuint64m2_t vcontrib = __riscv_vmv_v_x_u64m2(0ULL, vl);
        vcontrib = __riscv_vmerge_vvm_u64m2(vcontrib, vindex_plus2, m_eq2_active, vl);
        vcontrib = __riscv_vmerge_vvm_u64m2(vcontrib, vval_u64, m_prime, vl);
        vcontrib = __riscv_vmerge_vvm_u64m2(vcontrib, vlow_u64, m_comp_even, vl);

        vacc = __riscv_vadd_vv_u64m2(vacc, vcontrib, vl);
    }

    vuint64m1_t vzero64 = __riscv_vmv_v_x_u64m1(0ULL, vl);
    vuint64m1_t vsum = __riscv_vredsum_vs_u64m2_u64m1(vacc, vzero64, vl);
    unsigned long long sum = (unsigned long long)__riscv_vmv_x_s_u64m1_u64(vsum);
    return 1ULL + sum;
}
