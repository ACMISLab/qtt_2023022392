/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7091
 * Dataset record id: teacher::codenet_caf3a4656ab08153_variant_a::grounded_direct_v1
 * sample_id: codenet_caf3a4656ab08153_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int sieve_scatter_reduce(int limit, unsigned char *is_prime, int *bins, int bins_len, int stride, long long *total) {
    if (!is_prime || !bins || !total || limit < 0 || bins_len <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i <= limit; ++i) {
        is_prime[i] = 1;
    }
    if (limit >= 0) {
        is_prime[0] = 0;
    }
    if (limit >= 1) {
        is_prime[1] = 0;
    }

    for (int p = 2; p <= limit / p; ++p) {
        if (is_prime[p]) {
            for (int j = p * p; j <= limit; j += p) {
                is_prime[j] = 0;
            }
        }
    }

    long long acc = 0;
    int prime_seen = 0;
    for (int x = 2; x <= limit; ++x) {
        if (is_prime[x]) {
            int idx = (prime_seen * stride) % bins_len;
            bins[idx] += x;
            if ((bins[idx] & 1) == 0) {
                acc += (long long)bins[idx];
            } else {
                acc -= (long long)x;
            }
            ++prime_seen;
        } else if ((x % 5) == 0) {
            int idx = (x / 5) % bins_len;
            if (bins[idx] > 0) {
                bins[idx] -= 1;
            }
        }
    }

    *total = acc;
    return prime_seen;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_scatter_reduce(int limit, unsigned char *is_prime, int *bins, int bins_len, int stride, long long *total)
{
    if (!is_prime || !bins || !total || limit < 0 || bins_len <= 0 || stride <= 0) {
        return -1;
    }

    const int n = limit + 1;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vuint8m1_t vones = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vse8_v_u8m1((uint8_t *)is_prime + i, vones, vl);
        i += (int)vl;
    }

    is_prime[0] = 0;
    if (limit >= 1) is_prime[1] = 0;

    for (int p = 2; p <= limit / p; ++p) {
        if (is_prime[p]) {
            int j = p * p;
            size_t remaining = (size_t)(((limit - j) / p) + 1);
            uint8_t *base = (uint8_t *)is_prime + j;
            ptrdiff_t byte_stride = (ptrdiff_t)p;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1(remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0u, vl);
                __riscv_vsse8_v_u8m1(base, byte_stride, vzero, vl);
                base += (ptrdiff_t)vl * (ptrdiff_t)p;
                remaining -= vl;
            }
        }
    }

    long long acc = 0;
    int prime_seen = 0;
    for (int x = 2; x <= limit; ++x) {
        if (is_prime[x]) {
            int idx = (prime_seen * stride) % bins_len;
            bins[idx] += x;
            if ((bins[idx] & 1) == 0) {
                acc += (long long)bins[idx];
            } else {
                acc -= (long long)x;
            }
            ++prime_seen;
        } else if ((x % 5) == 0) {
            int idx = (x / 5) % bins_len;
            if (bins[idx] > 0) {
                bins[idx] -= 1;
            }
        }
    }

    *total = acc;
    return prime_seen;
}
