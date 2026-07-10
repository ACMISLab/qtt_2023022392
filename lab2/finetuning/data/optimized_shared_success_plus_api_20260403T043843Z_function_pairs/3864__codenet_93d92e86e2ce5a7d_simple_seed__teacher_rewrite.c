/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3864
 * Dataset record id: teacher::codenet_93d92e86e2ce5a7d_simple_seed::grounded_direct_v1
 * sample_id: codenet_93d92e86e2ce5a7d_simple_seed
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
void simple_sieve(int *prime, int N) {
    int i, j;
    for (i = 0; i <= N; ++i) {
        prime[i] = 1;
    }
    if (N >= 0) prime[0] = 0;
    if (N >= 1) prime[1] = 0;
    for (i = 2; (long long)i * i <= N; ++i) {
        if (prime[i]) {
            for (j = i * i; j <= N; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(int *prime, int N)
{
    if (N < 0) {
        return;
    }

    int32_t *p = (int32_t *)prime;
    size_t n = (size_t)N + 1u;

    for (size_t idx = 0; idx < n; ) {
        size_t vl = __riscv_vsetvl_e32m1(n - idx);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + (ptrdiff_t)idx, vone, vl);
        idx += vl;
    }

    prime[0] = 0;
    if (N >= 1) prime[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= (long long)N; ++i) {
        if (prime[i]) {
            int j = i * i;
            const ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j <= N) {
                size_t remaining = (size_t)(N - j) / (size_t)i + 1u;
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(p + (ptrdiff_t)j, byte_stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
