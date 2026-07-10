/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1761
 * Dataset record id: teacher::codenet_3f0e4bd5f0147a79_simple_seed::grounded_direct_v1
 * sample_id: codenet_3f0e4bd5f0147a79_simple_seed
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
void init_segment_prime_flags(long long a, long long b, unsigned char *is_prime_small, unsigned char *is_prime) {
    for (long long i = 0; i * i < b; ++i) is_prime_small[i] = 1;
    for (long long i = 0; i <= b - a; ++i) is_prime[i] = 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_segment_prime_flags(long long a, long long b, unsigned char *is_prime_small, unsigned char *is_prime)
{
    long long small_len_ll = 0;
    for (long long i = 0; i * i < b; ++i) {
        ++small_len_ll;
    }

    if (small_len_ll > 0) {
        unsigned char *p = is_prime_small;
        size_t n = (size_t)small_len_ll;
        while (n) {
            size_t vl = __riscv_vsetvl_e8m8(n);
            vuint8m8_t ones = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vse8_v_u8m8(p, ones, vl);
            p += vl;
            n -= vl;
        }
    }

    long long diff = b - a;
    if (diff >= 0) {
        unsigned char *p = is_prime;
        size_t n = (size_t)(diff + 1);
        while (n) {
            size_t vl = __riscv_vsetvl_e8m8(n);
            vuint8m8_t ones = __riscv_vmv_v_x_u8m8(1, vl);
            __riscv_vse8_v_u8m8(p, ones, vl);
            p += vl;
            n -= vl;
        }
    }
}
