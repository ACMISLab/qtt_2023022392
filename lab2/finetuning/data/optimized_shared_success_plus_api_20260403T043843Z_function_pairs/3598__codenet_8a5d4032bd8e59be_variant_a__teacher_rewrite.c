/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3598
 * Dataset record id: teacher::codenet_8a5d4032bd8e59be_variant_a::grounded_direct_v1
 * sample_id: codenet_8a5d4032bd8e59be_variant_a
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
long long compact_strided_primes(const int *input, int n, int stride, int *compact, int *flags, int *compact_count)
{
    int i, j, count = 0;
    long long weighted_sum = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (i = 0; i < n; ++i) {
        flags[i] = -1;
    }

    for (i = 0; i < n; i += stride) {
        int v = *(input + i);
        int is_prime = 1;

        if (v < 2) {
            is_prime = 0;
        } else if (v == 2) {
            is_prime = 1;
        } else if ((v & 1) == 0) {
            is_prime = 0;
        } else {
            for (j = 3; (long long)j * (long long)j <= (long long)v; j += 2) {
                if (v % j == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            compact[count] = v;
            if ((count & 1) == 0) {
                weighted_sum += (long long)v * (long long)(i + 1);
            } else {
                weighted_sum += (long long)v * (long long)(stride + 1);
            }
            count++;
        } else if (v > 0 && (v % 3) == 0) {
            flags[i] = 2;
        }
    }

    if (compact_count != 0) {
        *compact_count = count;
    }

    return weighted_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long compact_strided_primes(const int *input, int n, int stride, int *compact, int *flags, int *compact_count)
{
    int count = 0;
    long long weighted_sum = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(flags + i, vneg1, vl);
        i += (int)vl;
    }

    for (int i = 0; i < n; i += stride) {
        int v = *(input + i);
        int is_prime = 1;

        if (v < 2) {
            is_prime = 0;
        } else if (v == 2) {
            is_prime = 1;
        } else if ((v & 1) == 0) {
            is_prime = 0;
        } else {
            for (int j = 3; (long long)j * (long long)j <= (long long)v; j += 2) {
                if (v % j == 0) {
                    is_prime = 0;
                    break;
                }
            }
        }

        flags[i] = is_prime;
        if (is_prime) {
            compact[count] = v;
            if ((count & 1) == 0) {
                weighted_sum += (long long)v * (long long)(i + 1);
            } else {
                weighted_sum += (long long)v * (long long)(stride + 1);
            }
            count++;
        } else if (v > 0 && (v % 3) == 0) {
            flags[i] = 2;
        }
    }

    if (compact_count != 0) {
        *compact_count = count;
    }

    return weighted_sum;
}
