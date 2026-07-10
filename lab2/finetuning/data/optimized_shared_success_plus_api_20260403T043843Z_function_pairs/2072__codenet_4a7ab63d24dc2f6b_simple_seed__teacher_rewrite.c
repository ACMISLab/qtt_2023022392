/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2072
 * Dataset record id: teacher::codenet_4a7ab63d24dc2f6b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a7ab63d24dc2f6b_simple_seed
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
void mark_primes_simple(int PRIMENUM, int *restrict isPrime) {
    for (int i = 4; i < PRIMENUM; ++i) {
        int flag = 0;
        for (int j = 2; j * j <= i; ++j) {
            flag |= (i % j == 0);
        }
        if (flag == 0) {
            isPrime[i] = 1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes_simple(int PRIMENUM, int *restrict isPrime)
{
    if (PRIMENUM <= 4) {
        return;
    }

    int n = PRIMENUM;
    uint8_t *composite = (uint8_t *)calloc((size_t)n, 1);
    if (!composite) {
        for (int i = 4; i < n; ++i) {
            int flag = 0;
            for (int j = 2; j * j <= i; ++j) {
                flag |= (i % j == 0);
            }
            if (flag == 0) {
                isPrime[i] = 1;
            }
        }
        return;
    }

    composite[0] = 1;
    composite[1] = 1;

    for (int p = 2; (long long)p * (long long)p < (long long)n; ++p) {
        if (composite[p]) {
            continue;
        }

        int mult = p * p;
        while (mult < n) {
            size_t count = (size_t)((n - mult + p - 1) / p);
            size_t vl = __riscv_vsetvl_e8m1(count);
            vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
            __riscv_vsse8_v_u8m1(composite + mult, (ptrdiff_t)p, vone, vl);
            mult += p * (int)vl;
        }
    }

    for (int i = 4; i < n; ++i) {
        if (!composite[i]) {
            isPrime[i] = 1;
        }
    }

    free(composite);
}
