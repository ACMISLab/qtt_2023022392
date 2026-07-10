/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7083
 * Dataset record id: teacher::codenet_c5be1c5a769a4db3_simple_seed::grounded_direct_v1
 * sample_id: codenet_c5be1c5a769a4db3_simple_seed
 * split: val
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
void sieve_flags(int N, int *restrict isPrime) {
    if (N >= 0) {
        isPrime[0] = 0;
    }
    if (N >= 1) {
        isPrime[1] = 0;
    }
    for (int i = 2; i <= N; ++i) {
        isPrime[i] = 1;
    }
    for (int i = 2; i <= N; ++i) {
        if (isPrime[i]) {
            for (int j = i + i; j <= N; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_flags(int N, int *restrict isPrime)
{
    if (N < 0) {
        return;
    }

    isPrime[0] = 0;
    if (N >= 1) {
        isPrime[1] = 0;
    }

    for (int i = 2; i <= N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
        vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(isPrime + i, ones, vl);
        i += (int)vl;
    }

    for (int i = 2; i <= N; ++i) {
        if (isPrime[i]) {
            long long j = (long long)i + (long long)i;
            if (j > (long long)N) {
                continue;
            }
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j <= (long long)N) {
                long long remaining = ((long long)N - j) / (long long)i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(isPrime + (ptrdiff_t)j, byte_stride, vzero, vl);
                j += (long long)vl * (long long)i;
            }
        }
    }
}
