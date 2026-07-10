/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0694
 * Dataset record id: teacher::codenet_08e74edd001f81b6_simple_seed::grounded_direct_v1
 * sample_id: codenet_08e74edd001f81b6_simple_seed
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
void sieve_mark_composites(int *prime, int max_p) {
    for (int i = 2; i * i <= max_p; ++i) {
        if (prime[i]) {
            for (int j = i; i * j <= max_p; ++j) {
                prime[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(int *prime, int max_p)
{
    for (int i = 2; i <= max_p / i; ++i) {
        if (prime[i]) {
            int k = i * i;
            long stride_bytes = (long)i * (long)sizeof(int);

            while (k <= max_p) {
                int remaining = (max_p - k) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + k), stride_bytes, vzero, vl);
                k += (int)vl * i;
            }
        }
    }
}
