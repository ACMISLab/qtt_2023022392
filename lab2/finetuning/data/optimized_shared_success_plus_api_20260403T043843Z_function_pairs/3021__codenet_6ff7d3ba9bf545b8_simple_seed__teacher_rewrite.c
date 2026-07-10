/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3021
 * Dataset record id: teacher::codenet_6ff7d3ba9bf545b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_6ff7d3ba9bf545b8_simple_seed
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
void sieve_mark_composites(_Bool *restrict primes, int N_MAX) {
    for (int i = 2; i < N_MAX; ++i) {
        if (primes[i]) {
            for (int j = i * 2; j < N_MAX; j += i) {
                primes[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(_Bool *restrict primes, int N_MAX)
{
    for (int i = 2; i < N_MAX; ++i) {
        if (primes[i]) {
            int j = i + i;
            if (j >= N_MAX) {
                continue;
            }

            int count = (N_MAX - 1 - j) / i + 1;
            uint8_t *p = (uint8_t *)(void *)primes;

            while (count > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)count);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(p + j, (ptrdiff_t)i, vz, vl);
                j += (int)vl * i;
                count -= (int)vl;
            }
        }
    }
}
