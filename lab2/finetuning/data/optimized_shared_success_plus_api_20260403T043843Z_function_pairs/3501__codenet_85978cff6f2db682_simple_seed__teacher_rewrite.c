/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3501
 * Dataset record id: teacher::codenet_85978cff6f2db682_simple_seed::grounded_direct_v1
 * sample_id: codenet_85978cff6f2db682_simple_seed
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
int is_prime_by_odd_divisors(int n, const int *odd_divisors, int count) {
    int is_prime = (n > 1);
    is_prime = is_prime && (n == 2 || (n & 1) != 0);
    for (int i = 0; i < count; ++i) {
        int d = odd_divisors[i];
        int use = (d >= 3) && ((d & 1) == 1) && (d < n);
        int divisible = use && (n % d == 0);
        is_prime = is_prime && !divisible;
    }
    return is_prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime_by_odd_divisors(int n, const int *odd_divisors, int count)
{
    int is_prime = (n > 1) && (n == 2 || (n & 1) != 0);
    if (!is_prime || count <= 0) {
        return is_prime;
    }

    int i = 0;
    while (i < count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));

        vint32m1_t vd = __riscv_vle32_v_i32m1((const int32_t *)(odd_divisors + i), vl);

        vbool32_t m_ge3 = __riscv_vmsge_vx_i32m1_b32(vd, 3, vl);
        vbool32_t m_lt_n = __riscv_vmslt_vx_i32m1_b32(vd, n, vl);
        vint32m1_t vodd = __riscv_vand_vx_i32m1(vd, 1, vl);
        vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vodd, 1, vl);
        vbool32_t m_use = __riscv_vmand_mm_b32(m_ge3, m_lt_n, vl);
        m_use = __riscv_vmand_mm_b32(m_use, m_odd, vl);

        vint32m1_t vn = __riscv_vmv_v_x_i32m1(n, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1_m(m_use, vn, vd, vl);
        vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        vbool32_t m_hit = __riscv_vmand_mm_b32(m_use, m_div0, vl);
        if (__riscv_vcpop_m_b32(m_hit, vl) != 0) {
            return 0;
        }

        i += (int)vl;
    }

    return 1;
}
