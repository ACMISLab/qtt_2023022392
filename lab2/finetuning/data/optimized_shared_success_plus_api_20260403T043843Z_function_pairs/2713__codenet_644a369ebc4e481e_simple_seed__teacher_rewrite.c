/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2713
 * Dataset record id: teacher::codenet_644a369ebc4e481e_simple_seed::grounded_direct_v1
 * sample_id: codenet_644a369ebc4e481e_simple_seed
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
void sieve_flags(int n, int *prime) {
    for (int i = 0; i < n; ++i) {
        prime[i] = 1;
    }
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;

    for (int i = 2; i * i < n; ++i) {
        if (prime[i]) {
            for (int j = i * 2; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_flags(int n, int *prime)
{
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)prime + i, vone, vl);
        i += (int)vl;
    }

    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;

    for (int i = 2; i * i < n; ++i) {
        if (prime[i]) {
            int j = i + i;
            if (j >= n) {
                continue;
            }
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j < n) {
                size_t remaining = (size_t)((n - j + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), byte_stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
