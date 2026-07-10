/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5785
 * Dataset record id: teacher::codenet_f088a584518b8b67_simple_seed::grounded_direct_v1
 * sample_id: codenet_f088a584518b8b67_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int sieve_collect_primes(int primeMax, unsigned char *restrict isPrime, int *restrict primeNumbers) {
    if (primeMax < 2) {
        if (primeMax >= 0) {
            isPrime[0] = 0;
        }
        if (primeMax >= 1) {
            isPrime[1] = 0;
        }
        return 0;
    }

    for (int i = 0; i <= primeMax; ++i) {
        isPrime[i] = 1;
    }
    isPrime[0] = 0;
    isPrime[1] = 0;

    int primeCount = 0;
    for (int i = 2; i <= primeMax; ++i) {
        unsigned char prime = isPrime[i];
        if (prime) {
            primeNumbers[primeCount++] = i;
        }
        for (int j = prime ? (i * 2) : (primeMax + 1); j <= primeMax; j += i) {
            isPrime[j] = 0;
        }
    }

    return primeCount;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve_collect_primes(int primeMax, unsigned char *restrict isPrime, int *restrict primeNumbers)
{
    if (primeMax < 2) {
        if (primeMax >= 0) {
            isPrime[0] = 0;
        }
        if (primeMax >= 1) {
            isPrime[1] = 0;
        }
        return 0;
    }

    int nbytes = primeMax + 1;
    int i = 0;

    for (; i < nbytes && (((uintptr_t)(isPrime + i)) & 3u) != 0u; ++i) {
        isPrime[i] = 1;
    }

    int nwords = (nbytes - i) >> 2;
    int32_t *p32 = (int32_t *)(void *)(isPrime + i);
    int w = 0;
    while (w < nwords) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nwords - w));
        vint32m1_t v = __riscv_vmv_v_x_i32m1((int32_t)0x01010101, vl);
        __riscv_vse32_v_i32m1(p32 + w, v, vl);
        w += (int)vl;
    }

    i += (nwords << 2);
    for (; i < nbytes; ++i) {
        isPrime[i] = 1;
    }

    isPrime[0] = 0;
    isPrime[1] = 0;

    int primeCount = 0;
    for (int p = 2; p <= primeMax; ++p) {
        unsigned char prime = isPrime[p];
        if (prime) {
            primeNumbers[primeCount++] = p;
            int j = p * 2;
            if (j <= primeMax) {
                uint8_t *base = (uint8_t *)isPrime + j;
                ptrdiff_t stride = (ptrdiff_t)p;
                size_t count = (size_t)((primeMax - j) / p + 1);
                while (count) {
                    size_t vl = __riscv_vsetvl_e8m1(count);
                    vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
                    __riscv_vsse8_v_u8m1(base, stride, v0, vl);
                    base += (ptrdiff_t)(vl * (size_t)p);
                    count -= vl;
                }
            }
        }
    }

    return primeCount;
}
