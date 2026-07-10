/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3411
 * Dataset record id: teacher::codenet_817b8812cdf8fb91_simple_seed::grounded_direct_v1
 * sample_id: codenet_817b8812cdf8fb91_simple_seed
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
void sieve_mark_primes(int N, int *restrict is_prime) {
    for (int i = 0; i < N; ++i) {
        is_prime[i] = 1;
    }
    if (N > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < N; ++i) {
        if (is_prime[i]) {
            for (int m = i * 2; m < N; m += i) {
                is_prime[m] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int N, int *restrict is_prime) {
    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(is_prime + i, vone, vl);
        i += (int)vl;
    }
    if (N > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < N; ++i) {
        if (is_prime[i]) {
            int m = i * 2;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (m < N) {
                int remaining = (N - m + i - 1) / i;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(is_prime + m, stride, vz, vl);
                m += (int)((long long)i * (long long)vl);
            }
        }
    }
}
