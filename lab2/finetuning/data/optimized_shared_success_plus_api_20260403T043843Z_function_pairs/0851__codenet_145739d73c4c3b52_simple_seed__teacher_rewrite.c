/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0851
 * Dataset record id: teacher::codenet_145739d73c4c3b52_simple_seed::grounded_direct_v1
 * sample_id: codenet_145739d73c4c3b52_simple_seed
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
int update_prime_flags(unsigned char *is_prime, int n) {
    int p = 0;
    int limit = 2 * n;
    for (int i = 2; i <= limit; ++i) {
        int active = is_prime[i] != 0;
        p += active && (n < i);
        for (int j = 2 * i; active && j <= limit; j += i) {
            is_prime[j] = 0;
        }
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_prime_flags(unsigned char *is_prime, int n)
{
    int p = 0;
    int limit = 2 * n;

    for (int i = 2; i <= limit; ++i) {
        int active = is_prime[i] != 0;
        if (!active)
            continue;

        if (n < i)
            p += 1;

        int j0 = i + i;
        if (j0 > limit)
            continue;

        size_t remaining = (size_t)((limit - j0) / i + 1);
        int j = j0;
        const size_t step = (size_t)i;
        const ptrdiff_t stride_bytes = (ptrdiff_t)i;

        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e8m1(remaining);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(is_prime + j), stride_bytes, vzero, vl);
            j += (int)(vl * step);
            remaining -= vl;
        }
    }

    return p;
}
