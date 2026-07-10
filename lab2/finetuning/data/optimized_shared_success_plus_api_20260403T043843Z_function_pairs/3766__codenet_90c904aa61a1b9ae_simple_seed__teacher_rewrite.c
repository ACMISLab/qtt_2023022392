/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3766
 * Dataset record id: teacher::codenet_90c904aa61a1b9ae_simple_seed::grounded_direct_v1
 * sample_id: codenet_90c904aa61a1b9ae_simple_seed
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
void sieve_mark(int N, int *restrict prime) {
    if (N > 0) prime[0] = 0;
    if (N > 1) prime[1] = 0;
    for (int i = 2; i * i <= N; ++i) {
        if (prime[i] == 1) {
            for (int j = i * 2; j < N; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark(int N, int *restrict prime)
{
    if (N > 0) prime[0] = 0;
    if (N > 1) prime[1] = 0;

    if (N <= 2) return;

    for (int i = 2; i * i <= N; ++i) {
        if (prime[i] == 1) {
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            int j = i * 2;
            int32_t *base = (int32_t *)prime + j;

            while (j < N) {
                size_t elems = (size_t)((N - j + i - 1) / i);
                size_t vl = __riscv_vsetvl_e32m1(elems);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, stride_bytes, vz, vl);

                ptrdiff_t step = (ptrdiff_t)vl * (ptrdiff_t)i;
                base += step;
                j += (int)step;
            }
        }
    }
}
