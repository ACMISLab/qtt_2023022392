/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3445
 * Dataset record id: teacher::codenet_82bc981df81d41f5_variant_a::grounded_direct_v1
 * sample_id: codenet_82bc981df81d41f5_variant_a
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
int count_strided_primes(const int *data, int n, int start, int stride, int min_value) {
    int count = 0;
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }

    for (int i = start; i < n; i += stride) {
        int x = *(data + i);
        if (x < min_value || x < 2) {
            continue;
        }

        int is_prime = 1;
        for (int d = 2; d * d <= x; ++d) {
            if (x % d == 0) {
                is_prime = 0;
                break;
            }
        }

        if (is_prime) {
            count++;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_primes(const int *data, int n, int start, int stride, int min_value)
{
    if (data == 0 || n <= 0 || stride <= 0) {
        return 0;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        return 0;
    }

    int total = (n - start + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)total);
    vuint32m1_t vcount = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vx = __riscv_vlse32_v_i32m1((const int32_t *)(data + start + i * stride), byte_stride, vl);

        vbool32_t m_ge_min = __riscv_vmsge_vx_i32m1_b32(vx, min_value, vl);
        vbool32_t m_ge_2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_eligible = __riscv_vmand_mm_b32(m_ge_min, m_ge_2, vl);

        vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vx, 2, vl);
        vbool32_t m_prime = __riscv_vmand_mm_b32(m_eligible, m_eq2, vl);

        vbool32_t m_not2 = __riscv_vmnot_m_b32(m_eq2, vl);
        vbool32_t m_work = __riscv_vmand_mm_b32(m_eligible, m_not2, vl);

        vint32m1_t v_and1 = __riscv_vand_vx_i32m1(vx, 1, vl);
        vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(v_and1, 0, vl);
        vbool32_t m_odd = __riscv_vmnot_m_b32(m_even, vl);

        vbool32_t m_prime_cand = __riscv_vmand_mm_b32(m_work, m_odd, vl);

        for (int d = 3;; d += 2) {
            int dd = d * d;
            vbool32_t m_ge_dd = __riscv_vmsge_vx_i32m1_b32(vx, dd, vl);
            vbool32_t m_active = __riscv_vmand_mm_b32(m_prime_cand, m_ge_dd, vl);
            if (__riscv_vcpop_m_b32(m_active, vl) == 0) {
                break;
            }

            vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
            vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
            vbool32_t m_comp = __riscv_vmand_mm_b32(m_active, m_div0, vl);
            vbool32_t m_keep = __riscv_vmnot_m_b32(m_comp, vl);
            m_prime_cand = __riscv_vmand_mm_b32(m_prime_cand, m_keep, vl);
        }

        m_prime = __riscv_vmor_mm_b32(m_prime, m_prime_cand, vl);
        vcount = __riscv_vadd_vx_u32m1_m(m_prime, vcount, 1u, vl);

        i += (int)vl;
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcount, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
