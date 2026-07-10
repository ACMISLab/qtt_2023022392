/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1445
 * Dataset record id: teacher::codenet_34349d619e6da6b2_simple_seed::grounded_direct_v1
 * sample_id: codenet_34349d619e6da6b2_simple_seed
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
int primes_count(const int *primes, int n) {
    int count = 0;
    for (int i = n + 1; i <= 2 * n; ++i) {
        count += primes[i] != 0;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int primes_count(const int *primes, int n)
{
    if (n <= 0) {
        return 0;
    }

    const int *base = primes + (n + 1);
    unsigned long remaining = (unsigned long)n;

    unsigned long vlmax = __riscv_vsetvl_e32m1(remaining);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    unsigned long idx = 0;
    while (remaining >= vlmax) {
        vint32m1_t v = __riscv_vle32_v_i32m1(base + idx, vlmax);
        vbool32_t mask_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vlmax);
        vacc = __riscv_vadd_vx_i32m1_m(mask_nz, vacc, 1, vlmax);
        idx += vlmax;
        remaining -= vlmax;
    }

    if (remaining) {
        unsigned long vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t v = __riscv_vle32_v_i32m1(base + idx, vl);
        vbool32_t mask_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        vacc = __riscv_vadd_vx_i32m1_m(mask_nz, vacc, 1, vl);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vsum);
}
