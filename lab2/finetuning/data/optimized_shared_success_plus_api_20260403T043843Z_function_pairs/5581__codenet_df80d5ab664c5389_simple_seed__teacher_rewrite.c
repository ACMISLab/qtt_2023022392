/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5581
 * Dataset record id: teacher::codenet_df80d5ab664c5389_simple_seed::grounded_direct_v1
 * sample_id: codenet_df80d5ab664c5389_simple_seed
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
void eratosthenes(int n, unsigned char *restrict isprime) {
    for (int i = 0; i < n; ++i) {
        isprime[i] = 1u;
    }
    if (n > 0) isprime[0] = 0u;
    if (n > 1) isprime[1] = 0u;

    for (int i = 2; i * i < n; ++i) {
        if (isprime[i]) {
            for (int j = i * i; j < n; j += i) {
                isprime[j] = 0u;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratosthenes(int n, unsigned char *restrict isprime)
{
    if (n <= 0) return;

    size_t i = 0;
    const size_t nn = (size_t)n;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m8(nn - i);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8(1u, vl);
        __riscv_vse8_v_u8m8(isprime + i, v, vl);
        i += vl;
    }

    isprime[0] = 0u;
    if (n > 1) isprime[1] = 0u;

    for (int i = 2; i * i < n; ++i) {
        if (isprime[i]) {
            for (int j = i * i; j < n; j += i) {
                isprime[j] = 0u;
            }
        }
    }
}
