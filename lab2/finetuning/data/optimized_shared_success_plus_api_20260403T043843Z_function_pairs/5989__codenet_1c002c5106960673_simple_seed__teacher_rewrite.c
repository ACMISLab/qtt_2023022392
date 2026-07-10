/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5989
 * Dataset record id: teacher::codenet_1c002c5106960673_simple_seed::whitelist_strict_v1
 * sample_id: codenet_1c002c5106960673_simple_seed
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
void mark_composite_step(int *is_prime, int n, int i) {
    for (int j = i + i; j <= n; j += i) {
        is_prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composite_step(int *is_prime, int n, int i)
{
    if (i <= 0) return;

    int j = i + i;
    if (j > n) return;

    const long stride_bytes = (long)i * (long)sizeof(int32_t);

    while (j <= n) {
        int remaining = n - j;
        size_t count = (size_t)(remaining / i + 1);
        size_t vl = __riscv_vsetvl_e32m1(count);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), stride_bytes, vz, vl);
        j += (int)((size_t)i * vl);
    }
}
