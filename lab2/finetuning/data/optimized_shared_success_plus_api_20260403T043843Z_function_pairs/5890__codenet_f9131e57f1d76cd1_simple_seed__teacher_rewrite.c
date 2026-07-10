/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5890
 * Dataset record id: teacher::codenet_f9131e57f1d76cd1_simple_seed::grounded_direct_v1
 * sample_id: codenet_f9131e57f1d76cd1_simple_seed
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
void checkNumber(int n, int maxn, unsigned char *restrict isNotPrime) {
    isNotPrime[n] |= 0u;
    for (int i = 2; n * i < maxn; ++i) {
        isNotPrime[i * n] = 1u;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void checkNumber(int n, int maxn, unsigned char *restrict isNotPrime)
{
    isNotPrime[n] |= 0u;

    if (n == 0) return;

    int max_i = (maxn - 1) / n;
    if (max_i < 2) return;

    int remaining = max_i - 1;
    unsigned char *ptr = isNotPrime + n + n;
    ptrdiff_t stride = (ptrdiff_t)n;

    while (remaining > 0) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1u, vl);
        __riscv_vsse8_v_u8m1(ptr, stride, vone, vl);
        ptr += (ptrdiff_t)vl * stride;
        remaining -= (int)vl;
    }
}
