/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6024
 * Dataset record id: teacher::codenet_31a2f3f7342f44da_simple_seed::whitelist_strict_v1
 * sample_id: codenet_31a2f3f7342f44da_simple_seed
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
int count_primes_flags(int n, const int *is_prime) {
    int p = 0;
    for (int i = 2; i <= n; ++i) {
        p += is_prime[i] != 0;
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_primes_flags(int n, const int *is_prime)
{
    if (n < 2) return 0;

    int i = 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vlmax);

    while (i <= n) {
        size_t remaining = (size_t)(n - i + 1);
        size_t vl = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t v = __riscv_vle32_v_i32m1(is_prime + i, vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_u32m1_m(m, vacc, 1, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_u32m1_u32(vsum);
}
