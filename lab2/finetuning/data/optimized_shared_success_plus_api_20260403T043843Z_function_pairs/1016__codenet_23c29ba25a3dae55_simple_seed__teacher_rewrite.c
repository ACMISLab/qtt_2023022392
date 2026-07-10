/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1016
 * Dataset record id: teacher::codenet_23c29ba25a3dae55_simple_seed::grounded_direct_v1
 * sample_id: codenet_23c29ba25a3dae55_simple_seed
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
void prime_set(int n, int *prime) {
    n += 100;
    for (int i = 0; i < n; ++i) {
        prime[i] = 1;
    }
    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;
    for (int i = 2; i * i < n; ++i) {
        if (prime[i]) {
            for (int j = i * i; j < n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_set(int n, int *prime)
{
    n += 100;

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(n - i));
        vint32m8_t vone = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(prime + i), vone, vl);
        i += (int)vl;
    }

    if (n > 0) prime[0] = 0;
    if (n > 1) prime[1] = 0;

    for (int i = 2; i * i < n; ++i) {
        if (prime[i]) {
            int start = i * i;
            size_t remaining = ((size_t)(n - start) + (size_t)i - 1) / (size_t)i;
            ptrdiff_t byte_stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            int32_t *p = (int32_t *)(prime + start);

            size_t vlmax = __riscv_vsetvl_e32m8(remaining);
            vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vlmax);

            while (remaining) {
                size_t vl = __riscv_vsetvl_e32m8(remaining);
                __riscv_vsse32_v_i32m8(p, byte_stride, vzero, vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)i;
                remaining -= vl;
            }
        }
    }
}
