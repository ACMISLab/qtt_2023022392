/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1992
 * Dataset record id: teacher::codenet_481fa0930be087c7_simple_seed::grounded_direct_v1
 * sample_id: codenet_481fa0930be087c7_simple_seed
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
void segment_sieve(long long a, long long b, unsigned char *is_prime_small, unsigned char *is_prime) {
    for (long long i = 0; i * i < b; ++i) {
        is_prime_small[i] = 1;
    }
    for (long long i = 0; i < b - a; ++i) {
        is_prime[i] = 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void segment_sieve(long long a, long long b, unsigned char *is_prime_small, unsigned char *is_prime)
{
    long long limit = 0;
    if (b > 0) {
        long long i = 0;
        while ((unsigned __int128)i * (unsigned __int128)i < (unsigned __int128)b) {
            ++i;
        }
        limit = i;
    }

    {
        unsigned char *p = is_prime_small;
        size_t remaining = (size_t)limit;
        while (remaining) {
            size_t vl = __riscv_vsetvl_e8m8(remaining);
            vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((unsigned char)1, vl);
            __riscv_vse8_v_u8m8(p, vfill, vl);
            p += vl;
            remaining -= vl;
        }
    }

    {
        long long n = b - a;
        if (n > 0) {
            unsigned char *p = is_prime;
            size_t remaining = (size_t)n;
            while (remaining) {
                size_t vl = __riscv_vsetvl_e8m8(remaining);
                vuint8m8_t vfill = __riscv_vmv_v_x_u8m8((unsigned char)1, vl);
                __riscv_vse8_v_u8m8(p, vfill, vl);
                p += vl;
                remaining -= vl;
            }
        }
    }
}
