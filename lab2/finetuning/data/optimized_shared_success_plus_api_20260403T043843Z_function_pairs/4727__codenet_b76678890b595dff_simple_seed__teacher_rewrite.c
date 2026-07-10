/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4727
 * Dataset record id: teacher::codenet_b76678890b595dff_simple_seed::grounded_direct_v1
 * sample_id: codenet_b76678890b595dff_simple_seed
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
void sieve(int N, int *is_prime) {
  for (int i = 0; i <= N; ++i) is_prime[i] = 1;
  if (N >= 0) is_prime[0] = 0;
  if (N >= 1) is_prime[1] = 0;
  for (int i = 2; i <= N; ++i) {
    int keep = (i == 2) | (i & 1);
    is_prime[i] = is_prime[i] & keep;
  }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve(int N, int *is_prime)
{
    if (N < 0) return;

    size_t total = (size_t)N + 1u;
    size_t i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m8(total - i);
        vint32m8_t v1 = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(is_prime + i), v1, vl);
        i += vl;
    }

    is_prime[0] = 0;
    if (N >= 1) is_prime[1] = 0;

    if (N >= 4) {
        const ptrdiff_t byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);
        int idx = 4;
        int remaining = ((N - idx) / 2) + 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)remaining);
            vint32m8_t v0 = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vsse32_v_i32m8((int32_t *)(is_prime + idx), byte_stride, v0, vl);
            idx += (int)(vl * 2);
            remaining -= (int)vl;
        }
    }
}
