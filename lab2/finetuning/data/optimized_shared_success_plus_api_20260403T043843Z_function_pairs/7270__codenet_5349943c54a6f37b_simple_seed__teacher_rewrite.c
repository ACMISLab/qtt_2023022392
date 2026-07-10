/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7270
 * Dataset record id: teacher::codenet_5349943c54a6f37b_simple_seed::grounded_direct_v1
 * sample_id: codenet_5349943c54a6f37b_simple_seed
 * split: test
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
void sieve_mark_composites(unsigned char *restrict isPrime, int primemax) {
    for (int i = 2; i * i < primemax; ++i) {
        if (isPrime[i]) {
            for (int j = (i << 1); j < primemax; j += i) {
                if (isPrime[j]) {
                    isPrime[j] = 0;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(unsigned char *restrict isPrime, int primemax)
{
    if (primemax <= 2) {
        return;
    }

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)primemax; ++i) {
        if (!isPrime[i]) {
            continue;
        }

        int j = (i << 1);
        while (j < primemax) {
            size_t count = (size_t)(((int64_t)primemax - (int64_t)j + (int64_t)i - 1) / (int64_t)i);
            size_t vl = __riscv_vsetvl_e8m1(count);
            vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
            __riscv_vsse8_v_u8m1((uint8_t *)(isPrime + j), (ptrdiff_t)i, vz, vl);
            j += (int)((int64_t)vl * (int64_t)i);
        }
    }
}
