/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4964
 * Dataset record id: teacher::codenet_c23d69404937be20_simple_seed::grounded_direct_v1
 * sample_id: codenet_c23d69404937be20_simple_seed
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
void segment_sieve(long long a, long long b, unsigned char *is_prime) {
    long long n = b - a;
    for (long long i = 0; i < n; ++i) {
        is_prime[i] = (unsigned char)((a + i) >= 2);
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void segment_sieve(long long a, long long b, unsigned char *is_prime)
{
    long long n_ll = b - a;
    if (n_ll <= 0) {
        return;
    }
    size_t n = (size_t)n_ll;

    size_t zero_len;
    long long k_ll = 2 - a;
    if (k_ll <= 0) {
        zero_len = 0;
    } else if ((unsigned long long)k_ll >= (unsigned long long)n) {
        zero_len = n;
    } else {
        zero_len = (size_t)k_ll;
    }

    size_t pos = 0;
    size_t len = zero_len;
    while (len) {
        size_t vl = __riscv_vsetvl_e8m8(len);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(is_prime + pos, v, vl);
        pos += vl;
        len -= vl;
    }

    len = n - zero_len;
    while (len) {
        size_t vl = __riscv_vsetvl_e8m8(len);
        vuint8m8_t v = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(is_prime + pos, v, vl);
        pos += vl;
        len -= vl;
    }
}
