/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6660
 * Dataset record id: teacher::codenet_0b114c5f1229a5e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_0b114c5f1229a5e0_simple_seed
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
void mark_non_primes_for_index(int n, int i, int *is_prime)
{
    if (is_prime[i])
    {
        for (int j = 2 * i; j <= n; j += i)
            is_prime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes_for_index(int n, int i, int *is_prime)
{
    if (!is_prime[i]) {
        return;
    }

    if (i == 1) {
        int j = 2;
        if (j > n) {
            return;
        }
        size_t remaining = (size_t)(n - j + 1);
        while (remaining) {
            size_t vl = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8((int32_t *)(is_prime + j), vz, vl);
            j += (int)vl;
            remaining -= vl;
        }
        return;
    }

    int step = i;
    int j = 2 * i;
    if (j > n) {
        return;
    }

    ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
    while (j <= n) {
        size_t remaining = (size_t)((n - j) / step + 1);
        size_t vl = __riscv_vsetvl_e32m4(remaining);
        vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
        __riscv_vsse32_v_i32m4((int32_t *)(is_prime + j), stride, vz, vl);
        j += (int)(vl * (size_t)step);
    }
}
