/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6243
 * Dataset record id: teacher::codenet_c524bebde5b2d42b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c524bebde5b2d42b_simple_seed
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
void mark_non_primes(_Bool *restrict pr, int max) {
    pr[0] = 0;
    pr[1] = 0;

    for (int i = 0; i * i < max; ++i) {
        if (pr[i]) {
            for (int j = i * i; j <= max; j += i) {
                pr[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(_Bool *restrict pr, int max)
{
    pr[0] = 0;
    pr[1] = 0;

    uint8_t *restrict pr8 = (uint8_t *)(void *)pr;

    for (int i = 0; (int64_t)i * (int64_t)i < (int64_t)max; ++i) {
        if (i > 1 && pr8[i]) {
            int64_t j = (int64_t)i * (int64_t)i;
            if (j > (int64_t)max) {
                continue;
            }

            int64_t remaining = (((int64_t)max - j) / (int64_t)i) + 1;
            uint8_t *base = pr8 + j;
            ptrdiff_t bstride = (ptrdiff_t)i;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vzero = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1(base, bstride, vzero, vl);
                base += (ptrdiff_t)vl * bstride;
                remaining -= (int64_t)vl;
            }
        }
    }
}
