/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5142
 * Dataset record id: teacher::codenet_cafb8d7fcfdec09b_simple_seed::grounded_direct_v1
 * sample_id: codenet_cafb8d7fcfdec09b_simple_seed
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
void sieve_mark_composites_simple(int n, unsigned char *restrict prime) {
    int limit = 1;
    while ((long long)limit * (long long)limit <= (long long)n) {
        ++limit;
    }
    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            for (int j = i + i; j <= n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_composites_simple(int n, unsigned char *restrict prime)
{
    int limit = 1;
    while ((long long)limit * (long long)limit <= (long long)n) {
        ++limit;
    }

    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            int j = i + i;
            while (j <= n) {
                int remaining = n - j;
                size_t avl = (size_t)(remaining / i + 1);
                size_t vl = __riscv_vsetvl_e8m8(avl);
                vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
                __riscv_vsse8_v_u8m8((uint8_t *)(prime + j), (long)i, vz, vl);
                j += (int)vl * i;
            }
        }
    }
}
