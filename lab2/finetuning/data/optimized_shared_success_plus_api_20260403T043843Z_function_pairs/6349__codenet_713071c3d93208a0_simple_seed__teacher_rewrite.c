/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6349
 * Dataset record id: teacher::codenet_713071c3d93208a0_simple_seed::skeleton_first_v1
 * sample_id: codenet_713071c3d93208a0_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void sieve_mark(int *prime, int maxnum) {
    for (int i = 2; i * i < maxnum; ++i) {
        int active = prime[i] != 0;
        for (int j = i * i; j < maxnum; j += i) {
            prime[j] = active ? 0 : prime[j];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *prime, int maxnum)
{
    for (int i = 2; i * i < maxnum; ++i) {
        if (prime[i] == 0)
            continue;

        int j = i * i;
        ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

        while (j < maxnum) {
            size_t rem = (size_t)((maxnum - j + i - 1) / i);
            size_t vl = __riscv_vsetvl_e32m1(rem);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride, vzero, vl);
            j += (int)(vl * (size_t)i);
        }
    }
}
