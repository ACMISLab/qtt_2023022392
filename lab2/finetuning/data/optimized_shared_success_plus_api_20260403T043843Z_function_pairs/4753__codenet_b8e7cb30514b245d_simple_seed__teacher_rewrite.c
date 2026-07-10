/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4753
 * Dataset record id: teacher::codenet_b8e7cb30514b245d_simple_seed::grounded_direct_v1
 * sample_id: codenet_b8e7cb30514b245d_simple_seed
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
void sieve_mark(int *prime, int max_n) {
    for (int i = 0; i <= max_n; ++i) {
        prime[i] = 1;
    }
    if (max_n >= 0) prime[0] = 0;
    if (max_n >= 1) prime[1] = 0;

    for (int i = 2; i <= max_n; ++i) {
        if (prime[i]) {
            for (int j = i * 2; j <= max_n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *prime, int max_n)
{
    if (max_n < 0) return;

    {
        int32_t *p32 = (int32_t *)prime;
        size_t n = (size_t)max_n + 1;
        size_t off = 0;
        while (off < n) {
            size_t vl = __riscv_vsetvl_e32m1(n - off);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p32 + off, vone, vl);
            off += vl;
        }
    }

    prime[0] = 0;
    if (max_n >= 1) prime[1] = 0;

    for (int i = 2; i <= max_n; ++i) {
        if (prime[i]) {
            int j = i + i;
            const long byte_stride = (long)i * (long)sizeof(int);
            while (j <= max_n) {
                int remaining = ((max_n - j) / i) + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), byte_stride, vzero, vl);
                j += (int)vl * i;
            }
        }
    }
}
