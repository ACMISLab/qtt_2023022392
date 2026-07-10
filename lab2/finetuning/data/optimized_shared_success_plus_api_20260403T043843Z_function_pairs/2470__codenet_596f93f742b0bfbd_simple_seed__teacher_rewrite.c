/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2470
 * Dataset record id: teacher::codenet_596f93f742b0bfbd_simple_seed::grounded_direct_v1
 * sample_id: codenet_596f93f742b0bfbd_simple_seed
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
void sieve_mark(int *prime, int kN) {
    if (kN > 0) prime[0] = 0;
    if (kN > 1) prime[1] = 0;
    for (int i = 2; i < kN; ++i) {
        if (prime[i]) {
            for (int j = i + i; j < kN; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int *prime, int kN)
{
    if (kN > 0) prime[0] = 0;
    if (kN > 1) prime[1] = 0;

    for (int i = 2; i < kN; ++i) {
        if (prime[i]) {
            int j = i + i;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

            while (j < kN) {
                int span = kN - j;
                size_t count = (size_t)((span + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(count);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride, vzero, vl);

                j += (int)((int64_t)i * (int64_t)vl);
            }
        }
    }
}
