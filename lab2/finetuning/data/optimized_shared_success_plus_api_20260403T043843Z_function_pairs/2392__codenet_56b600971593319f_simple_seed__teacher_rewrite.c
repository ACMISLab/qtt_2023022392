/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2392
 * Dataset record id: teacher::codenet_56b600971593319f_simple_seed::grounded_direct_v1
 * sample_id: codenet_56b600971593319f_simple_seed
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
void init_segment_prime_flags(long a, long b, _Bool *is_prime_small, _Bool *is_prime) {
    long range = b - a;
    for (long i = 0; i * i <= b; ++i) {
        is_prime_small[i] = 1;
    }
    for (long i = 0; i < range; ++i) {
        is_prime[i] = 1;
    }
    for (long i = 2; i * i <= b && (i - 2) < range; ++i) {
        is_prime[i - 2] = is_prime[i - 2] && is_prime_small[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_segment_prime_flags(long a, long b, _Bool *is_prime_small, _Bool *is_prime)
{
    long range = b - a;

    long small_n = 0;
    if (b >= 0) {
        unsigned long long x = (unsigned long long)b;
        unsigned long long lo = 0, hi = 3037000500ULL;
        while (lo + 1 < hi) {
            unsigned long long mid = (lo + hi) >> 1;
            if (mid <= x / mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        small_n = (long)(lo + 1);
    }

    if (small_n > 0) {
        uint8_t *p = (uint8_t *)is_prime_small;
        long n = small_n;
        for (long i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
            __riscv_vse8_v_u8m8(p + i, v, vl);
            i += (long)vl;
        }
    }

    if (range > 0) {
        uint8_t *p = (uint8_t *)is_prime;
        long n = range;
        for (long i = 0; i < n; ) {
            size_t vl = __riscv_vsetvl_e8m8((size_t)(n - i));
            vuint8m8_t v = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
            __riscv_vse8_v_u8m8(p + i, v, vl);
            i += (long)vl;
        }
    }
}
