/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3685
 * Dataset record id: teacher::codenet_8d1fc7d7796450fc_variant_a::grounded_direct_v1
 * sample_id: codenet_8d1fc7d7796450fc_variant_a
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
int sieve_select_weighted(int n, unsigned char *mark, const int *signal, int signal_stride, int *primes_out, int out_cap, long long *score_out)
{
    int i, j;
    int prime_index = 0;
    int kept = 0;
    long long score = 0;

    if (score_out) {
        *score_out = 0;
    }
    if (n < 2 || mark == 0 || signal == 0 || signal_stride <= 0) {
        return 0;
    }

    for (i = 0; i <= n; ++i) {
        mark[i] = 0;
    }
    mark[0] = 1;
    mark[1] = 1;

    for (i = 2; i <= n / i; ++i) {
        if (mark[i] == 0) {
            for (j = i * i; j <= n; j += i) {
                mark[j] = 1;
            }
        }
    }

    for (i = 2; i <= n; ++i) {
        if (mark[i] == 0) {
            int v = signal[prime_index * signal_stride];
            if ((v > 0 && (i % 4 != 1)) || (v < 0 && (i % 4 == 1)) || v == 0) {
                int mag = (v >= 0) ? v : -v;
                score += (long long)(i + 1) * (long long)(mag + 1);
                if (primes_out != 0 && kept < out_cap) {
                    primes_out[kept] = i;
                }
                ++kept;
            } else {
                score -= i;
            }
            ++prime_index;
        }
    }

    if (score_out) {
        *score_out = score;
    }
    return kept;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_select_weighted(int n, unsigned char *mark, const int *signal, int signal_stride, int *primes_out, int out_cap, long long *score_out)
{
    int i, j;
    int prime_index = 0;
    int kept = 0;
    long long score = 0;

    if (score_out) {
        *score_out = 0;
    }
    if (n < 2 || mark == 0 || signal == 0 || signal_stride <= 0) {
        return 0;
    }

    {
        int total = n + 1;
        int p = 0;
        while (p < total && (((uintptr_t)(mark + p)) & (uintptr_t)7) != 0) {
            mark[p] = 0;
            ++p;
        }

        {
            int rem = total - p;
            size_t words = (size_t)rem / 8;
            int64_t *dst64 = (int64_t *)(void *)(mark + p);
            size_t w = 0;
            while (w < words) {
                size_t vl = __riscv_vsetvl_e64m1(words - w);
                vint64m1_t vz = __riscv_vmv_v_x_i64m1(0, vl);
                __riscv_vse64_v_i64m1(dst64 + w, vz, vl);
                w += vl;
            }
            p += (int)(words * 8);
        }

        while (p < total) {
            mark[p] = 0;
            ++p;
        }
    }

    mark[0] = 1;
    mark[1] = 1;

    for (i = 2; i <= n / i; ++i) {
        if (mark[i] == 0) {
            j = i * i;
            int step = i;
            int count = (n - j) / step + 1;
            unsigned char *dst = mark + j;
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)count);
                vuint8m1_t vone = __riscv_vmv_v_x_u8m1((uint8_t)1, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)dst, step, vone, vl);
                dst += (int)vl * step;
                count -= (int)vl;
            }
        }
    }

    for (i = 2; i <= n; ++i) {
        if (mark[i] == 0) {
            int v = signal[prime_index * signal_stride];
            if ((v > 0 && (i % 4 != 1)) || (v < 0 && (i % 4 == 1)) || v == 0) {
                int mag = (v >= 0) ? v : -v;
                score += (long long)(i + 1) * (long long)(mag + 1);
                if (primes_out != 0 && kept < out_cap) {
                    primes_out[kept] = i;
                }
                ++kept;
            } else {
                score -= i;
            }
            ++prime_index;
        }
    }

    if (score_out) {
        *score_out = score;
    }
    return kept;
}
