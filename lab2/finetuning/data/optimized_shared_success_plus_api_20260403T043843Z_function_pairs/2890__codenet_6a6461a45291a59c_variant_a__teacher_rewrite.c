/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2890
 * Dataset record id: teacher::codenet_6a6461a45291a59c_variant_a::grounded_direct_v1
 * sample_id: codenet_6a6461a45291a59c_variant_a
 * split: train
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
int reduce_prime_stride(const int *data, int count, int stride, int *flags) {
    if (!data || !flags || count <= 0 || stride <= 0) {
        return 0;
    }

    int max_value = 0;
    for (int i = 0; i < count; ++i) {
        int v = *(data + i * stride);
        if (v > max_value) {
            max_value = v;
        }
    }

    int limit = 0;
    while ((limit + 1) <= max_value / (limit + 1)) {
        ++limit;
    }

    int primes[5000];
    int prime_count = 0;
    for (int candidate = 2; candidate <= limit; ++candidate) {
        int is_prime = 1;
        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            if (p > candidate / p) {
                break;
            }
            if (candidate % p == 0) {
                is_prime = 0;
                break;
            }
        }
        if (is_prime && prime_count < 5000) {
            primes[prime_count++] = candidate;
        }
    }

    int reduced = 0;
    for (int i = 0; i < count; ++i) {
        int x = *(data + i * stride);
        int is_prime = (x >= 2) ? 1 : 0;

        if (is_prime) {
            for (int j = 0; j < prime_count; ++j) {
                int p = primes[j];
                if (p > x / p) {
                    break;
                }
                if (x % p == 0) {
                    is_prime = (x == p) ? 1 : 0;
                    break;
                }
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            reduced += x;
        } else if (x > 1) {
            reduced -= (x & 1) ? 1 : 2;
        }
    }

    return reduced;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_prime_stride(const int *data, int count, int stride, int *flags)
{
    if (!data || !flags || count <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t vmaxv = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= count; i += (int)vlmax) {
        vint32m1_t vx = __riscv_vlse32_v_i32m1(data + i * stride, byte_stride, vlmax);
        vmaxv = __riscv_vmax_vv_i32m1(vmaxv, vx, vlmax);
    }

    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vzero, vlmax);
    int max_value = (int)__riscv_vmv_x_s_i32m1_i32(vred);

    for (; i < count; ++i) {
        int v = *(data + i * stride);
        if (v > max_value) {
            max_value = v;
        }
    }

    int limit = 0;
    while ((limit + 1) <= max_value / (limit + 1)) {
        ++limit;
    }

    int primes[5000];
    int prime_count = 0;
    for (int candidate = 2; candidate <= limit; ++candidate) {
        int is_prime = 1;
        for (int j = 0; j < prime_count; ++j) {
            int p = primes[j];
            if (p > candidate / p) {
                break;
            }
            if (candidate % p == 0) {
                is_prime = 0;
                break;
            }
        }
        if (is_prime && prime_count < 5000) {
            primes[prime_count++] = candidate;
        }
    }

    int reduced = 0;
    for (int i = 0; i < count; ++i) {
        int x = *(data + i * stride);
        int is_prime = (x >= 2) ? 1 : 0;

        if (is_prime) {
            for (int j = 0; j < prime_count; ++j) {
                int p = primes[j];
                if (p > x / p) {
                    break;
                }
                if (x % p == 0) {
                    is_prime = (x == p) ? 1 : 0;
                    break;
                }
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            reduced += x;
        } else if (x > 1) {
            reduced -= (x & 1) ? 1 : 2;
        }
    }

    return reduced;
}
