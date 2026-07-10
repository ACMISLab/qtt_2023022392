/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4450
 * Dataset record id: teacher::codenet_abe4903b3964cf89_simple_seed::grounded_direct_v1
 * sample_id: codenet_abe4903b3964cf89_simple_seed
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
void simple_sieve(int *is_prime, int lim) {
    for (int i = 0; i < lim; ++i) {
        is_prime[i] = 1;
    }
    if (lim > 0) {
        is_prime[0] = 0;
    }
    if (lim > 1) {
        is_prime[1] = 0;
    }
    for (int i = 2; i * i < lim; ++i) {
        if (is_prime[i]) {
            for (int j = i * i; j < lim; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_sieve(int *is_prime, int lim)
{
    if (lim <= 0) {
        return;
    }

    for (int i = 0; i < lim; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(lim - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)is_prime + i, vone, vl);
        i += (int)vl;
    }

    is_prime[0] = 0;
    if (lim > 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; (long long)p * (long long)p < (long long)lim; ++p) {
        if (is_prime[p]) {
            int start = p * p;
            ptrdiff_t stride_bytes = (ptrdiff_t)p * (ptrdiff_t)sizeof(int32_t);
            for (int j = start; j < lim;) {
                int count = (lim - j + p - 1) / p;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)is_prime + j, stride_bytes, vzero, vl);
                j += (int)((long long)vl * (long long)p);
            }
        }
    }
}
