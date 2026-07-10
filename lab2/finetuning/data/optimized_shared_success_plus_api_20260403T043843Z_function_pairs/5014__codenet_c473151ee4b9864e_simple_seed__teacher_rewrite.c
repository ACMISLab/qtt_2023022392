/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5014
 * Dataset record id: teacher::codenet_c473151ee4b9864e_simple_seed::grounded_direct_v1
 * sample_id: codenet_c473151ee4b9864e_simple_seed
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
void sieve(int n, unsigned char *restrict is_prime) {
    for (int i = 0; i <= n; ++i) {
        is_prime[i] = 1;
    }
    if (n >= 0) is_prime[0] = 0;
    if (n >= 1) is_prime[1] = 0;

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            for (int j = i + i; j <= n; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve(int n, unsigned char *restrict is_prime) {
    if (n < 0) {
        return;
    }

    size_t total = (size_t)n + 1u;
    size_t idx = 0;
    while (idx < total) {
        size_t vl = __riscv_vsetvl_e8m1(total - idx);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)is_prime + idx, vone, vl);
        idx += vl;
    }

    is_prime[0] = 0;
    if (n >= 1) {
        is_prime[1] = 0;
    }

    for (int i = 2; i <= n; ++i) {
        if (is_prime[i]) {
            int j = i + i;
            if (j > n) {
                continue;
            }

            size_t count = (size_t)((n - j) / i + 1);
            uint8_t *p = (uint8_t *)is_prime + j;
            ptrdiff_t stride = (ptrdiff_t)i;
            while (count != 0) {
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(p, stride, vzero, vl);
                p += (ptrdiff_t)(vl * (size_t)i);
                count -= vl;
            }
        }
    }
}
