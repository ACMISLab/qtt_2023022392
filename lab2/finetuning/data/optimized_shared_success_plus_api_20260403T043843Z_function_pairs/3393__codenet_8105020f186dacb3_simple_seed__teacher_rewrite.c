/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3393
 * Dataset record id: teacher::codenet_8105020f186dacb3_simple_seed::grounded_direct_v1
 * sample_id: codenet_8105020f186dacb3_simple_seed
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
void eratos(int n, unsigned char *restrict prime) {
    for (int i = 0; i < n; ++i) prime[i] = 1;
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i * i < n; ++i) {
        unsigned char is_prime = prime[i];
        for (int m = i + i; m < n; m += i) {
            prime[m] = is_prime ? 0 : prime[m];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, unsigned char *restrict prime)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(prime + i), v, vl);
        i += (int)vl;
    }

    prime[0] = (unsigned char)0;
    if (n > 1) {
        prime[1] = (unsigned char)0;
    }

    for (int p = 2; p * p < n; ++p) {
        if (!prime[p]) {
            continue;
        }

        int m = p * p;
        ptrdiff_t stride = (ptrdiff_t)p;
        while (m < n) {
            size_t remaining = (size_t)(n - m);
            size_t count = (remaining + (size_t)p - 1) / (size_t)p;
            size_t vl = __riscv_vsetvl_e8m8(count);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vsse8_v_u8m8((uint8_t *)(prime + m), stride, vz, vl);
            m += (int)(vl * (size_t)p);
        }
    }
}
