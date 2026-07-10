/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5619
 * Dataset record id: teacher::codenet_e2d5c21c4046e62f_simple_seed::grounded_direct_v1
 * sample_id: codenet_e2d5c21c4046e62f_simple_seed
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
void sieve_flags(int n, _Bool *restrict prime) {
    if (n > 0) {
        prime[0] = 0;
    }
    if (n > 1) {
        prime[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        prime[i] = 1;
    }

    for (int i = 2; i * i < n; ++i) {
        for (int j = i * i; j < n; j += i) {
            prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_flags(int n, _Bool *restrict prime)
{
    if (n <= 0) {
        return;
    }

    uint8_t *p8 = (uint8_t *)prime;

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8(p8 + i, vone, vl);
        i += (int)vl;
    }

    p8[0] = (uint8_t)0;
    if (n > 1) {
        p8[1] = (uint8_t)0;
    }

    for (int p = 2; p * p < n; ++p) {
        int j = p * p;
        long stride = (long)p;

        while (j < n) {
            int remaining = (n - j + p - 1) / p;
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vsse8_v_u8m8(p8 + j, stride, vz, vl);
            j += (int)vl * p;
        }
    }
}
