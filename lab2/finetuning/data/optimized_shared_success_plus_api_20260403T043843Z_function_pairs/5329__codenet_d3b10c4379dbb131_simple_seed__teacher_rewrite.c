/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5329
 * Dataset record id: teacher::codenet_d3b10c4379dbb131_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3b10c4379dbb131_simple_seed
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
void mark_prime_multiples(int *restrict prime, int n, int i)
{
    if (i > 0 && i < n && prime[i]) {
        for (int j = 0; i * (j + 2) < n; ++j) {
            prime[i * (j + 2)] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_prime_multiples(int *restrict prime, int n, int i)
{
    if (!(i > 0 && i < n && prime[i])) {
        return;
    }

    int64_t k = (int64_t)i + (int64_t)i;
    ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

    while (k < (int64_t)n) {
        int64_t diff = (int64_t)n - k;
        size_t count = (size_t)((diff + (int64_t)i - 1) / (int64_t)i);
        size_t vl = __riscv_vsetvl_e32m1(count);

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)prime + k, stride_bytes, vzero, vl);

        k += (int64_t)vl * (int64_t)i;
    }
}
