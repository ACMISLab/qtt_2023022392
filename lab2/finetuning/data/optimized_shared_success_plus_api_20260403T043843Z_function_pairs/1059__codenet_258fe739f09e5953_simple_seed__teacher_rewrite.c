/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1059
 * Dataset record id: teacher::codenet_258fe739f09e5953_simple_seed::grounded_direct_v1
 * sample_id: codenet_258fe739f09e5953_simple_seed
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
void mark_composites(int *is_prime, int n, int p) {
    for (int j = p + p; j < n; j += p) {
        is_prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *is_prime, int n, int p)
{
    for (int j = p + p; j < n;) {
        int rem = (n - j + p - 1) / p;
        size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), (ptrdiff_t)p * 4, vzero, vl);
        j += (int)vl * p;
    }
}
