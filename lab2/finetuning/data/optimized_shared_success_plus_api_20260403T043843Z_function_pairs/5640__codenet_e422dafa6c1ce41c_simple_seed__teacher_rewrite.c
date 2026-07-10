/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5640
 * Dataset record id: teacher::codenet_e422dafa6c1ce41c_simple_seed::grounded_direct_v1
 * sample_id: codenet_e422dafa6c1ce41c_simple_seed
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
void sieve_mark_composites(int *restrict prime, int max) {
    if (max > 1) {
        prime[1] = 0;
    }
    for (int i = 2; (long long)i * i < max; ++i) {
        int is_prime = (prime[i] != 0);
        for (int j = i + i; j < max; j += i) {
            prime[j] = is_prime ? 0 : prime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(int *restrict prime, int max)
{
    if (max > 1) {
        prime[1] = 0;
    }

    for (int i = 2; (long long)i * (long long)i < (long long)max; ++i) {
        if (prime[i] != 0) {
            int j = i + i;
            long byte_stride = (long)i * (long)sizeof(int32_t);

            while (j < max) {
                int remaining = (max - 1 - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), byte_stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
