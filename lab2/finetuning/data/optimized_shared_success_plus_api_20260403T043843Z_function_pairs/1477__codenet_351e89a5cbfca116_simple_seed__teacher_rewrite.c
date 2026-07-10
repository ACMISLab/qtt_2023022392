/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1477
 * Dataset record id: teacher::codenet_351e89a5cbfca116_simple_seed::grounded_direct_v1
 * sample_id: codenet_351e89a5cbfca116_simple_seed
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
void init_prime_flags(int n, int *restrict prime) {
    for (int i = 0; i < n; ++i) {
        prime[i] = 1;
    }
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i < n; ++i) {
        for (int m = i + i; m < n; m += i) {
            prime[m] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void init_prime_flags(int n, int *restrict prime)
{
    if (n <= 0)
        return;

    int32_t *p = (int32_t *)prime;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, v1, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (n > 1)
        p[1] = 0;

    for (int i = 2; (int64_t)i * (int64_t)i < (int64_t)n; ++i) {
        if (p[i] == 0)
            continue;

        int m = i * i;
        const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);

        while (m < n) {
            size_t count = (size_t)((n - m + i - 1) / i);
            size_t vl = __riscv_vsetvl_e32m1(count);
            vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(p + m, stride_bytes, v0, vl);
            m += (int)(vl * (size_t)i);
        }
    }
}
