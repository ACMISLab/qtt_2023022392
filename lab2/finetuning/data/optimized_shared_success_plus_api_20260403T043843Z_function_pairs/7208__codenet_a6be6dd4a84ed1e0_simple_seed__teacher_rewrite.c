/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7208
 * Dataset record id: teacher::codenet_a6be6dd4a84ed1e0_simple_seed::skeleton_first_v1
 * sample_id: codenet_a6be6dd4a84ed1e0_simple_seed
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
void mark_segment_multiples(long long a, long long b, int p, int *is_prime) {
    long long start = ((a + p - 1) / p) * p;
    if (start < 2LL * p) {
        start = 2LL * p;
    }
    for (long long j = start; j < b; j += p) {
        is_prime[j - a] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_segment_multiples(long long a, long long b, int p, int *is_prime)
{
    long long start = ((a + (long long)p - 1) / (long long)p) * (long long)p;
    if (start < 2LL * (long long)p) {
        start = 2LL * (long long)p;
    }
    if (start >= b) {
        return;
    }

    long long diff = b - start;
    long long count = (diff > 0) ? ((diff - 1) / (long long)p + 1) : 0;
    if (count <= 0) {
        return;
    }

    int *base = is_prime + (ptrdiff_t)(start - a);
    ptrdiff_t stride = (ptrdiff_t)p * (ptrdiff_t)sizeof(int);

    while (count > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)count);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1((int32_t *)base, stride, vz, vl);

        base += (ptrdiff_t)vl * (ptrdiff_t)p;
        count -= (long long)vl;
    }
}
