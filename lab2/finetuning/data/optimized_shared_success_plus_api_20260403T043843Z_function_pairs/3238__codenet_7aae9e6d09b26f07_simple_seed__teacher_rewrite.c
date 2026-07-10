/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3238
 * Dataset record id: teacher::codenet_7aae9e6d09b26f07_simple_seed::grounded_direct_v1
 * sample_id: codenet_7aae9e6d09b26f07_simple_seed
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
void simple_sieve(int n, int *isPrime) {
    for (int i = 0; i < n; ++i) {
        isPrime[i] = 1;
    }
    if (n > 0) isPrime[0] = 0;
    if (n > 1) isPrime[1] = 0;

    for (int i = 2; i < n; ++i) {
        if (isPrime[i]) {
            for (int j = 2 * i; j < n; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(int n, int *isPrime)
{
    if (n <= 0) {
        return;
    }

    int32_t *p = (int32_t *)isPrime;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (n > 1) {
        p[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (p[i]) {
            int j = i + i;
            if (j >= n) {
                continue;
            }

            int count = (n - j + i - 1) / i;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

            int32_t *base = p + j;
            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                __riscv_vsse32_v_i32m1(base, stride_bytes, vzero, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)i;
                remaining -= (int)vl;
            }
        }
    }
}
