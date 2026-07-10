/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4315
 * Dataset record id: teacher::codenet_a550c763a0f816c2_simple_seed::grounded_direct_v1
 * sample_id: codenet_a550c763a0f816c2_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int is_prime_from_divisors(int n, const int *divisors, int divisor_count) {
    int is_prime = (n >= 2) ? 1 : 0;
    for (int i = 0; i < divisor_count; ++i) {
        int d = divisors[i];
        int in_range = (d >= 2) && (d <= n / d);
        int divisible = in_range && (n % d == 0);
        is_prime = divisible ? 0 : is_prime;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_from_divisors(int n, const int *divisors, int divisor_count)
{
    int is_prime = (n >= 2) ? 1 : 0;

    if (divisor_count <= 0) {
        return is_prime;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)divisor_count);
    vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vbool32_t m_any = __riscv_vmseq_vx_i32m1_b32(vzero, 1, vlmax);

    for (size_t i = 0; i < (size_t)divisor_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)divisor_count - i);
        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(divisors + i), vl);

        vbool32_t m_ge2 = __riscv_vmsge_vx_i32m1_b32(vd, 2, vl);
        vint32m1_t vq = __riscv_vdiv_vv_i32m1(vn, vd, vl);
        vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vd, vq, vl);
        vbool32_t m_inrange = __riscv_vmand_mm_b32(m_ge2, m_le, vl);

        vint32m1_t vr = __riscv_vrem_vv_i32m1(vn, vd, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vr, 0, vl);
        vbool32_t m_div = __riscv_vmand_mm_b32(m_inrange, m_rem0, vl);

        m_any = __riscv_vmor_mm_b32(m_any, m_div, vl);
        i += vl;
    }

    if (__riscv_vcpop_m_b32(m_any, vlmax) != 0) {
        is_prime = 0;
    }

    return is_prime;
}
