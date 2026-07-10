/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6671
 * Dataset record id: teacher::codenet_165a81f110d0858b_simple_seed::grounded_direct_v1
 * sample_id: codenet_165a81f110d0858b_simple_seed
 * split: val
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
void sieve_mark_multiples(int *prime, int max, int p) {
    for (int j = p * p; j <= max; j += p) {
        prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_multiples(int *prime, int max, int p)
{
    int j = p * p;
    if (j > max) return;

    int32_t *base = (int32_t *)(prime + j);
    ptrdiff_t stride = (ptrdiff_t)p * (ptrdiff_t)sizeof(*prime);
    size_t remaining = (size_t)((max - j) / p + 1);

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(base, stride, vz, vl);
        base += (ptrdiff_t)((int)vl * p);
        remaining -= vl;
    }
}
