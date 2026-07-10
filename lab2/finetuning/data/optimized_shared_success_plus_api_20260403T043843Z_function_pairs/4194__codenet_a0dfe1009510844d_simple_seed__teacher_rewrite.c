/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4194
 * Dataset record id: teacher::codenet_a0dfe1009510844d_simple_seed::grounded_direct_v1
 * sample_id: codenet_a0dfe1009510844d_simple_seed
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
void sieve_zero_multiples(int N, int *restrict arr) {
    for (int i = 2; (long long)i * (long long)i < (long long)N; ++i) {
        if (arr[i]) {
            for (int j = i * 2; j <= N; j += i) {
                arr[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_zero_multiples(int N, int *restrict arr)
{
    for (int i = 2; (long long)i * (long long)i < (long long)N; ++i) {
        if (arr[i]) {
            const ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            int j = i * 2;
            while (j <= N) {
                size_t remaining = (size_t)(((N - j) / i) + 1);
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(arr + j), stride, vz, vl);
                j += (int)((size_t)i * vl);
            }
        }
    }
}
