/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5320
 * Dataset record id: teacher::codenet_d37095b703434621_simple_seed::grounded_direct_v1
 * sample_id: codenet_d37095b703434621_simple_seed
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
int is_prime_with_divisors(int n, const int *divisors, int divisor_count) {
    if (n < 2) return 0;
    if (n == 2) return 1;
    if (n % 2 == 0) return 0;
    int prime = 1;
    for (int k = 0; k < divisor_count; ++k) {
        int i = *(divisors + k);
        int hit = (i >= 3) && (i <= n / i) && (n % i == 0);
        prime = hit ? 0 : prime;
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_with_divisors(int n, const int *divisors, int divisor_count)
{
    if (n < 2) return 0;
    if (n == 2) return 1;
    if ((n & 1) == 0) return 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vbool32_t any_hit = __riscv_vmclr_m_b32(vlmax);

    for (int k = 0; k < divisor_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(divisor_count - k));
        vint32m1_t vdiv = __riscv_vle32_v_i32m1((const int32_t *)(divisors + k), vl);

        vbool32_t m_ge3 = __riscv_vmsge_vx_i32m1_b32(vdiv, 3, vl);
        vbool32_t m_lt3 = __riscv_vmslt_vx_i32m1_b32(vdiv, 3, vl);
        vint32m1_t vdiv_safe = __riscv_vmerge_vxm_i32m1(vdiv, 1, m_lt3, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vquot = __riscv_vdiv_vv_i32m1(vn, vdiv_safe, vl);
        vbool32_t m_le = __riscv_vmsle_vv_i32m1_b32(vdiv, vquot, vl);

        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vn, vdiv_safe, vl);
        vbool32_t m_rem0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);

        vbool32_t m_hit = __riscv_vmand_mm_b32(m_ge3, m_le, vl);
        m_hit = __riscv_vmand_mm_b32(m_hit, m_rem0, vl);
        any_hit = __riscv_vmor_mm_b32(any_hit, m_hit, vl);

        k += (int)vl;
    }

    return __riscv_vcpop_m_b32(any_hit, vlmax) == 0;
}
