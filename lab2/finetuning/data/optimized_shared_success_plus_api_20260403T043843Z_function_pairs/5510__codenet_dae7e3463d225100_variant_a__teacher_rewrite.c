/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5510
 * Dataset record id: teacher::codenet_dae7e3463d225100_variant_a::grounded_direct_v1
 * sample_id: codenet_dae7e3463d225100_variant_a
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
int sieve_stride_reduce(const int *samples, int n, int upperbound, int stride, unsigned char *prime_flag, long long *sum_out) {
    if (samples == 0 || prime_flag == 0 || sum_out == 0 || n < 0 || upperbound < 1 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i <= upperbound; ++i) {
        prime_flag[i] = 1;
    }
    prime_flag[0] = 0;
    prime_flag[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= upperbound; ++i) {
        if (prime_flag[i]) {
            for (int j = i * i; j <= upperbound; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int idx = 0; idx < n; idx += stride) {
        long long v = samples[idx];
        if (v < 0) {
            v = -v;
        }

        if (v <= upperbound && prime_flag[(int)v]) {
            acc += v;
            ++kept;
        } else if (v <= upperbound && ((idx / stride) % 2 == 0)) {
            prime_flag[(int)v] = 0;
        }
    }

    *sum_out = acc;
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_stride_reduce(const int *samples, int n, int upperbound, int stride, unsigned char *prime_flag, long long *sum_out)
{
    if (samples == 0 || prime_flag == 0 || sum_out == 0 || n < 0 || upperbound < 1 || stride <= 0) {
        return -1;
    }

    int limit = upperbound + 1;
    for (int i = 0; i < limit;) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)(limit - i));
        vuint8m8_t vones = __riscv_vmv_v_x_u8m8((uint8_t)1, vl);
        __riscv_vse8_v_u8m8((uint8_t *)(prime_flag + i), vones, vl);
        i += (int)vl;
    }
    prime_flag[0] = 0;
    prime_flag[1] = 0;

    for (int i = 2; (long long)i * (long long)i <= upperbound; ++i) {
        if (prime_flag[i]) {
            for (int j = i * i; j <= upperbound; j += i) {
                prime_flag[j] = 0;
            }
        }
    }

    long long acc = 0;
    int kept = 0;
    for (int idx = 0; idx < n; idx += stride) {
        long long v = samples[idx];
        if (v < 0) {
            v = -v;
        }

        if (v <= (long long)upperbound && prime_flag[(int)v]) {
            acc += v;
            ++kept;
        } else if (v <= (long long)upperbound && ((idx / stride) % 2 == 0)) {
            prime_flag[(int)v] = 0;
        }
    }

    *sum_out = acc;
    return kept;
}
