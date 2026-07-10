/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0676
 * Dataset record id: teacher::codenet_076d33380ba1c863_simple_seed::grounded_direct_v1
 * sample_id: codenet_076d33380ba1c863_simple_seed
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
void mark_non_primes(int *isPrime, int max_n, int i) {
    for (int j = i * 2; j < max_n; j += i) {
        isPrime[j] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(int *isPrime, int max_n, int i)
{
    int j = i * 2;
    if (i <= 0 || j >= max_n) {
        return;
    }

    if (i == 1) {
        int32_t *p = (int32_t *)(isPrime + j);
        size_t n = (size_t)(max_n - j);
        while (n) {
            size_t vl = __riscv_vsetvl_e32m4(n);
            vint32m4_t vz = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4(p, vz, vl);
            p += vl;
            n -= vl;
        }
        return;
    }

    int64_t jj = (int64_t)j;
    int64_t ii = (int64_t)i;
    int64_t nn = (int64_t)max_n;
    size_t remaining = (size_t)(((nn - 1) - jj) / ii + 1);

    int32_t *base = (int32_t *)(isPrime + j);
    ptrdiff_t stride = (ptrdiff_t)((ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t));

    while (remaining) {
        size_t vl = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vsse32_v_i32m1(base, stride, vz, vl);
        base = (int32_t *)((char *)base + (ptrdiff_t)vl * stride);
        remaining -= vl;
    }
}
