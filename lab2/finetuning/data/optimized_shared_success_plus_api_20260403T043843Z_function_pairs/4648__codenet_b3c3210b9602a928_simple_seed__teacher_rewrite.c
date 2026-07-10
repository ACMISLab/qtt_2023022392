/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4648
 * Dataset record id: teacher::codenet_b3c3210b9602a928_simple_seed::grounded_direct_v1
 * sample_id: codenet_b3c3210b9602a928_simple_seed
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
void eratos(int n, int *prime) {
    for (int i = 0; i <= n; ++i) prime[i] = 1;
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i * i <= n; ++i) {
        if (prime[i]) {
            for (int j = i + i; j <= n; j += i) prime[j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void eratos(int n, int *prime)
{
    if (n >= 0) {
        int i = 0;
        int32_t *p32 = (int32_t *)prime;
        while (i <= n) {
            size_t remaining = (size_t)((unsigned int)(n - i) + 1u);
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1(p32 + i, vone, vl);
            i += (int)vl;
        }
    }

    prime[0] = 0;
    prime[1] = 0;

    for (int i = 2; i * i <= n; ++i) {
        if (prime[i]) {
            int j = i + i;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (j <= n) {
                size_t count = (size_t)((n - j) / i) + 1u;
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
