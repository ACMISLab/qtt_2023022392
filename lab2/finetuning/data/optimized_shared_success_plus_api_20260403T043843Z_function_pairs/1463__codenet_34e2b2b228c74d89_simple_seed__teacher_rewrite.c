/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1463
 * Dataset record id: teacher::codenet_34e2b2b228c74d89_simple_seed::grounded_direct_v1
 * sample_id: codenet_34e2b2b228c74d89_simple_seed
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
void mark_composites_sieve(int n, unsigned char *restrict is_prime) {
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            for (int j = 2 * i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites_sieve(int n, unsigned char *restrict is_prime)
{
    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            if (j > n) continue;

            size_t remaining = (size_t)((n - j) / i + 1);
            size_t vlmax = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vlmax);
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + j), (ptrdiff_t)i, vz, vl);
                j += (int)(vl * (size_t)i);
                remaining -= vl;
            }
        }
    }
}
