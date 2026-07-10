/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0765
 * Dataset record id: teacher::codenet_0f2b3378079255d7_simple_seed::grounded_direct_v1
 * sample_id: codenet_0f2b3378079255d7_simple_seed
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
void mark_multiples_if_prime(int n, int i, int *prime) {
    if (prime[i] != 0) {
        for (int j = i * 2; j <= n * 2; j += i) {
            prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
#include <riscv_vector.h>

#include <stddef.h>
#include <stdint.h>

void mark_multiples_if_prime(int n, int i, int *prime)
{
    if (prime[i] == 0) return;

    int j = i * 2;
    int limit = n * 2;
    ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(*prime);

    while (j <= limit) {
        int remaining = (limit - j) / i + 1;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride_bytes, vzero, vl);
        j += (int)vl * i;
    }
}
