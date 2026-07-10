/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2635
 * Dataset record id: teacher::codenet_6031d31811767fd6_simple_seed::grounded_direct_v1
 * sample_id: codenet_6031d31811767fd6_simple_seed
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
int sieve_collect_primes(int max_t, int *restrict table, int *restrict prime) {
    int prime_count = 0;
    for (int i = 2; i < max_t; ++i) {
        if (table[i]) {
            prime[prime_count++] = i;
            for (int j = i + i; j < max_t; j += i) {
                table[j] = 0;
            }
        }
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes(int max_t, int *restrict table, int *restrict prime)
{
    int prime_count = 0;
    if (max_t <= 2) {
        return 0;
    }

    for (int i = 2; i < max_t; ++i) {
        if (table[i] == 0) {
            continue;
        }
        prime[prime_count++] = i;

        int step = i;
        int j = i + i;
        if (j >= max_t) {
            continue;
        }

        ptrdiff_t stride_bytes = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        while (j < max_t) {
            int remaining = (max_t - j + step - 1) / step;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(table + j), stride_bytes, vzero, vl);
            j += (int)vl * step;
        }
    }

    return prime_count;
}
