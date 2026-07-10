/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5706
 * Dataset record id: teacher::codenet_e91b99b551b46f4a_simple_seed::grounded_direct_v1
 * sample_id: codenet_e91b99b551b46f4a_simple_seed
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
void sieve_mark_primes(int maxn, int *isprime) {
    int i, j;
    for (i = 0; i <= maxn; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    isprime[1] = 0;
    for (i = 2; i * i <= maxn; ++i) {
        if (isprime[i]) {
            for (j = 2 * i; j <= maxn; j += i) {
                isprime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int maxn, int *isprime)
{
    int idx = 0;
    for (; idx <= maxn; ) {
        size_t remaining = (size_t)(maxn - idx) + 1;
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(isprime + idx), vone, vl);
        idx += (int)vl;
    }

    isprime[0] = 0;
    isprime[1] = 0;

    for (int i = 2; i * i <= maxn; ++i) {
        if (isprime[i]) {
            int j = i * i;
            ptrdiff_t bstride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            for (; j <= maxn; ) {
                size_t cnt = (size_t)((maxn - j) / i) + 1;
                size_t vl = __riscv_vsetvl_e32m1(cnt);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isprime + j), bstride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
