/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0758
 * Dataset record id: teacher::codenet_0e1dbd014cf1fb6a_simple_seed::grounded_direct_v1
 * sample_id: codenet_0e1dbd014cf1fb6a_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int isPrime(int i, const int *primes, int prime_count) {
    if (i <= 1) return 0;
    for (int k = 0; k < prime_count; ++k) {
        int p = primes[k];
        if (p >= i) break;
        if (i % p == 0) return 0;
    }
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(int i, const int *primes, int prime_count)
{
    if (i <= 1) return 0;

    int k = 0;
    while (k < prime_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prime_count - k));

        vint32m1_t vp = __riscv_vle32_v_i32m1((const int32_t *)(primes + k), vl);
        vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vp, (int32_t)i, vl);
        vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vp, (int32_t)i, vl);

        vint32m1_t vi = __riscv_vmv_v_x_i32m1((int32_t)i, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vi, vp, vl);

        vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(vrem, (int32_t)0, vl);
        vbool32_t m_div = __riscv_vmand_mm_b32(m_zero, m_lt, vl);

        if (__riscv_vcpop_m_b32(m_div, vl) != 0) return 0;
        if (__riscv_vcpop_m_b32(m_ge, vl) != 0) return 1;

        k += (int)vl;
    }

    return 1;
}
