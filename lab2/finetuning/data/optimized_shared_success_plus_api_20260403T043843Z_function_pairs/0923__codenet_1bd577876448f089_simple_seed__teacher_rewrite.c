/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0923
 * Dataset record id: teacher::codenet_1bd577876448f089_simple_seed::grounded_direct_v1
 * sample_id: codenet_1bd577876448f089_simple_seed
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
void mark_prime_candidates(unsigned char *isPrime, int n) {
    for (int i = 0; i < n; ++i) {
        isPrime[i] = (unsigned char)(i >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_candidates(unsigned char *isPrime, int n)
{
    if (n <= 0)
        return;

    const size_t nn = (size_t)n;
    size_t i = 0;
    while (i < nn) {
        size_t vl = __riscv_vsetvl_e8m1(nn - i);
        vuint8m1_t v = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(void *)(isPrime + i), v, vl);
        i += vl;
    }

    isPrime[0] = (unsigned char)0;
    if (n > 1)
        isPrime[1] = (unsigned char)0;
}
