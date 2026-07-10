/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1760
 * Dataset record id: teacher::codenet_3f017f6b8259d269_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f017f6b8259d269_simple_seed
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
void mark_non_primes(unsigned char *isPrime, int max_prime, int i) {
    for (int j = 2 * i; j <= max_prime; j += i) {
        isPrime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(unsigned char *isPrime, int max_prime, int i)
{
    int start = i + i;

    if (i <= 0) {
        for (int j = start; j <= max_prime; j += i) {
            isPrime[j] = 0;
        }
        return;
    }

    if (start > max_prime) {
        return;
    }

    unsigned char *base = isPrime + start;
    size_t count = (size_t)((max_prime - start) / i) + 1;
    ptrdiff_t stride = (ptrdiff_t)i;

    while (count) {
        size_t vl = __riscv_vsetvl_e8m8(count);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vsse8_v_u8m8(base, stride, vz, vl);
        base += vl * (size_t)i;
        count -= vl;
    }
}
