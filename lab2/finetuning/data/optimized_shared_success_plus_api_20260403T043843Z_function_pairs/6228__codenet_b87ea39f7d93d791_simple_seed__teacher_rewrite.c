/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6228
 * Dataset record id: teacher::codenet_b87ea39f7d93d791_simple_seed::whitelist_strict_v1
 * sample_id: codenet_b87ea39f7d93d791_simple_seed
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
void sieve_mark_composites(unsigned char *restrict prime, int n) {
    if (n > 1) {
        prime[1] = 0;
    }
    for (int i = 2; i < n; ++i) {
        if (prime[i]) {
            for (int j = i + i; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites(unsigned char *restrict prime, int n)
{
    if (n > 1) {
        prime[1] = 0;
    }

    for (int i = 2; i < n; ++i) {
        if (!prime[i]) {
            continue;
        }

        int j = i + i;
        while (j < n) {
            int remaining = n - j;
            if (remaining <= 0) {
                break;
            }

            size_t count = (size_t)((remaining + i - 1) / i);
            size_t vl = __riscv_vsetvl_e8m1(count);
            vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
            __riscv_vsse8_v_u8m1(&prime[j], (ptrdiff_t)i, vzero, vl);
            j += (int)((long long)i * (long long)vl);
        }
    }
}
