/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2112
 * Dataset record id: teacher::codenet_4c5963172011bf66_simple_seed::grounded_direct_v1
 * sample_id: codenet_4c5963172011bf66_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void mark_prime_step(int N, int step, int *isPrime) {
    if (step < 2) {
        step = 2;
    }
    for (int i = 2; i <= N; ++i) {
        isPrime[i] = 1;
    }
    for (int j = step + step; j <= N; j += step) {
        isPrime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_step(int N, int step, int *isPrime)
{
    if (step < 2) {
        step = 2;
    }

    if (N >= 2) {
        int i = 2;
        int32_t *p = (int32_t *)isPrime;
        while (i <= N) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
            vint32m1_t ones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p + i, ones, vl);
            i += (int)vl;
        }
    }

    {
        int start = step + step;
        if (start <= N) {
            int count = (N - start) / step + 1;
            ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
            int32_t *base = (int32_t *)isPrime + start;

            int idx = 0;
            int32_t *ptr = base;
            while (idx < count) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
                vint32m1_t zeros = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(ptr, byte_stride, zeros, vl);
                ptr += (ptrdiff_t)vl * (ptrdiff_t)step;
                idx += (int)vl;
            }
        }
    }
}
