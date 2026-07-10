/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7183
 * Dataset record id: teacher::codenet_6c2f1b379d415696_simple_seed::whitelist_strict_v1
 * sample_id: codenet_6c2f1b379d415696_simple_seed
 * split: val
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
void sieve_step(int n, int p, int *is_prime) {
    for (int i = 0; i <= n; ++i) {
        int old = is_prime[i];
        int is_mult = (p > 1) && (i >= p + p) && ((i % p) == 0);
        is_prime[i] = (old != 0) && (i >= 2) && !is_mult;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_step(int n, int p, int *is_prime)
{
    if (n < 0) return;

    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    int i = 2;
    while (i <= n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n + 1 - i));
        vint32m1_t vold = __riscv_vle32_v_i32m1((const int32_t *)(is_prime + i), vl);
        vbool32_t mnz = __riscv_vmsne_vx_i32m1_b32(vold, 0, vl);

        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(is_prime + i), v0, vl);
        __riscv_vse32_v_i32m1_m(mnz, (int32_t *)(is_prime + i), v1, vl);

        i += (int)vl;
    }

    if (p > 1) {
        int start = p + p;
        for (int m = start; m <= n; m += p) {
            is_prime[m] = 0;
        }
    }
}
