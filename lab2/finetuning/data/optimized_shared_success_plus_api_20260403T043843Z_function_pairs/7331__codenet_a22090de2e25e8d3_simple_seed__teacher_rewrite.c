/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7331
 * Dataset record id: teacher::codenet_a22090de2e25e8d3_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a22090de2e25e8d3_simple_seed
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
void makePrime(_Bool *restrict prime, int n) {
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i <= n / i; ++i) {
        if (prime[i]) {
            for (int j = i + i; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makePrime(_Bool *restrict prime, int n)
{
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;

    for (int i = 2; i <= n / i; ++i) {
        if (!prime[i]) continue;

        int j = i + i;
        while (j < n) {
            int remaining = (n - 1 - j) / i + 1;
            size_t vl = __riscv_vsetvl_e8m8((size_t)remaining);
            vuint8m8_t vz = __riscv_vmv_v_x_u8m8((uint8_t)0, vl);
            __riscv_vsse8_v_u8m8((uint8_t *)prime + (size_t)j, (ptrdiff_t)i, vz, vl);
            j += (int)(vl * (size_t)i);
        }
    }
}
