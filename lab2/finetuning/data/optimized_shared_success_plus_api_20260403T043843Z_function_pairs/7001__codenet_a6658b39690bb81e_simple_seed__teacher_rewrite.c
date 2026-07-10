/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7001
 * Dataset record id: teacher::codenet_a6658b39690bb81e_simple_seed::grounded_direct_v1
 * sample_id: codenet_a6658b39690bb81e_simple_seed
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
void simple_seed_sieve(int N, int *restrict prime) {
    for (int i = 0; i < N; ++i) {
        prime[i] = 1;
    }
    if (N > 0) prime[0] = 0;
    if (N > 1) prime[1] = 0;

    for (int i = 2; i * i <= N; ++i) {
        if (prime[i] == 1) {
            for (int j = i * 2; j < N; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve(int N, int *restrict prime)
{
    int i = 0;
    while (i < N) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime + i), vone, vl);
        i += (int)vl;
    }

    if (N > 0) prime[0] = 0;
    if (N > 1) prime[1] = 0;

    for (int p = 2; p * p <= N; ++p) {
        if (prime[p] == 1) {
            int j = p * 2;
            ptrdiff_t bstride = (ptrdiff_t)p * (ptrdiff_t)sizeof(int);
            while (j < N) {
                size_t rem = (size_t)((N - 1 - j) / p + 1);
                size_t vl = __riscv_vsetvl_e32m1(rem);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), bstride, vzero, vl);
                j += (int)(vl * (size_t)p);
            }
        }
    }
}
