/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5143
 * Dataset record id: teacher::codenet_cb1c065c1b3a48ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_cb1c065c1b3a48ba_simple_seed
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
void sieve_mark_primes(int *isPrime, int n) {
    int i, j;
    if (!isPrime || n <= 0) return;
    for (i = 0; i < n; ++i) {
        isPrime[i] = (i >= 2);
    }
    for (i = 2; i * i < n; ++i) {
        if (isPrime[i]) {
            for (j = i * 2; j < n; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int *isPrime, int n)
{
    int i, j;
    if (!isPrime || n <= 0) return;

    int idx = 0;
    while (idx < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - idx));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(isPrime + idx), v1, vl);
        idx += (int)vl;
    }
    if (n > 0) isPrime[0] = 0;
    if (n > 1) isPrime[1] = 0;

    for (i = 2; i * i < n; ++i) {
        if (isPrime[i]) {
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            j = i + i;
            while (j < n) {
                int remaining = (n - 1) - j;
                size_t avl = (size_t)(remaining / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(isPrime + j), byte_stride, vz, vl);
                j += (int)vl * i;
            }
        }
    }
}
