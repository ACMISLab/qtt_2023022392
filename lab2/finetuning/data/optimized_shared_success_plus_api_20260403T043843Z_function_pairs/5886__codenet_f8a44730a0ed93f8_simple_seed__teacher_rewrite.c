/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5886
 * Dataset record id: teacher::codenet_f8a44730a0ed93f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_f8a44730a0ed93f8_simple_seed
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
void sieve_mark_primes(int N, unsigned char *restrict isPrime) {
    for (int i = 2; i <= N; ++i) {
        isPrime[i] = 1u;
    }
    for (int i = 2; i <= N; ++i) {
        int limit = isPrime[i] ? N : (i + i - 1);
        for (int j = i + i; j <= limit; j += i) {
            isPrime[j] = 0u;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int N, unsigned char *restrict isPrime)
{
    if (N < 2) return;

    int i = 2;
    while (i <= N) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(N - i + 1));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1(isPrime + i, vone, vl);
        i += (int)vl;
    }

    for (int p = 2; p <= N; ++p) {
        if (!isPrime[p]) continue;
        int start = p + p;
        if (start > N) continue;

        int remaining = (N - start) / p + 1;
        unsigned char *ptr = isPrime + start;
        ptrdiff_t stride = (ptrdiff_t)p;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0u, vl);
            __riscv_vsse8_v_u8m1(ptr, stride, vzero, vl);
            ptr += (ptrdiff_t)vl * stride;
            remaining -= (int)vl;
        }
    }
}
