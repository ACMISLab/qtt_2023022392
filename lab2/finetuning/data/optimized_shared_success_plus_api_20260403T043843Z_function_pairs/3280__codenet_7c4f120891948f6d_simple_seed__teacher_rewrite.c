/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3280
 * Dataset record id: teacher::codenet_7c4f120891948f6d_simple_seed::grounded_direct_v1
 * sample_id: codenet_7c4f120891948f6d_simple_seed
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
int isPrime(int p, const int *primes, int prime_count) {
    int prime = 1;
    for (int i = 0; i < prime_count; ++i) {
        prime = prime && (p % primes[i] != 0);
    }
    return prime;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int isPrime(int p, const int *primes, int prime_count)
{
    int i = 0;
    while (i < prime_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(prime_count - i));
        vint32m1_t vpr = __riscv_vle32_v_i32m1(&primes[i], vl);
        vint32m1_t vp = __riscv_vmv_v_x_i32m1(p, vl);
        vint32m1_t vrem = __riscv_vrem_vv_i32m1(vp, vpr, vl);
        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
        long first = __riscv_vfirst_m_b32(m, vl);
        if (first >= 0) return 0;
        i += (int)vl;
    }
    return 1;
}
