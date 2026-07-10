/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5314
 * Dataset record id: teacher::codenet_d33a075d66fcf920_simple_seed::grounded_direct_v1
 * sample_id: codenet_d33a075d66fcf920_simple_seed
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
void sieve_odd_mark(unsigned char *restrict prime, int max) {
    int limit = 0;
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)max) {
        ++limit;
    }
    limit += 1;

    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            for (int j = i + i; j <= max; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_odd_mark(unsigned char *restrict prime, int max)
{
    int limit = 0;
    while ((long long)(limit + 1) * (long long)(limit + 1) <= (long long)max) {
        ++limit;
    }
    limit += 1;

    for (int i = 3; i <= limit; i += 2) {
        if (prime[i]) {
            int j0 = i + i;
            if (j0 > max) continue;

            unsigned char *p = prime + j0;
            ptrdiff_t stride = (ptrdiff_t)i;
            const size_t step = (size_t)i;
            size_t count = (size_t)((max - j0) / i) + 1u;

            while (count) {
                size_t vl = __riscv_vsetvl_e8m1(count);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)p, stride, vz, vl);
                p += (ptrdiff_t)(vl * step);
                count -= vl;
            }
        }
    }
}
