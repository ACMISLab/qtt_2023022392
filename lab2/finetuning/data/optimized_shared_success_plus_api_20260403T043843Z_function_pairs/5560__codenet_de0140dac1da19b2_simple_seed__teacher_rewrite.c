/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5560
 * Dataset record id: teacher::codenet_de0140dac1da19b2_simple_seed::grounded_direct_v1
 * sample_id: codenet_de0140dac1da19b2_simple_seed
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
void sieve_mark_primes(int n, int *restrict p) {
    for (int i = 0; i <= n; ++i) {
        p[i] = 1;
    }

    if (n >= 0) p[0] = 0;
    if (n >= 1) p[1] = 0;

    for (int i = 2; i * i <= n; ++i) {
        if (p[i] == 1) {
            for (int j = i * i; j <= n; j += i) {
                p[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_primes(int n, int *restrict p)
{
    if (n < 0) return;

    int32_t *p32 = (int32_t *)p;
    int total = n + 1;

    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p32 + i, vone, vl);
        i += (int)vl;
    }

    p[0] = 0;
    if (n >= 1) p[1] = 0;

    for (int i = 2; i * i <= n; ++i) {
        if (p[i] == 1) {
            int j = i * i;
            size_t count = (size_t)((n - j) / i + 1);
            int32_t *base = p32 + j;
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(*p32);

            while (count) {
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1(base, stride, vzero, vl);
                base += (ptrdiff_t)vl * i;
                count -= vl;
            }
        }
    }
}
