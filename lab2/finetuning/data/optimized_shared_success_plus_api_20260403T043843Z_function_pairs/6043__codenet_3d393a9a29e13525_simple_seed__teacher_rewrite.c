/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6043
 * Dataset record id: teacher::codenet_3d393a9a29e13525_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3d393a9a29e13525_simple_seed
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
void sieve_mark(int *prime, int max) {
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= max; ++i) {
        if (prime[i]) {
            for (int j = 2; i * j <= max; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *prime, int max)
{
    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i * i <= max; ++i) {
        if (prime[i]) {
            int limit = max / i;
            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            for (int j = 2; j <= limit;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - j + 1));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                int32_t *base = (int32_t *)&prime[i * j];
                __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);
                j += (int)vl;
            }
        }
    }
}
