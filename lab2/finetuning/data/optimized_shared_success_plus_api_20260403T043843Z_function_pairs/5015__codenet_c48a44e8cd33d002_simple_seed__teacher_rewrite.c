/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5015
 * Dataset record id: teacher::codenet_c48a44e8cd33d002_simple_seed::grounded_direct_v1
 * sample_id: codenet_c48a44e8cd33d002_simple_seed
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
void mark_primes(int max_n, int *prime) {
    prime[0] = 0;
    prime[1] = 0;
    for (int i = 2; i <= max_n; ++i)
        prime[i] = 1;
    for (int i = 2; i <= max_n; ++i)
        if (prime[i])
            for (int j = i + i; j <= max_n; j += i)
                prime[j] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_primes(int max_n, int *prime) {
    prime[0] = 0;
    prime[1] = 0;

    if (max_n >= 2) {
        int i = 2;
        while (i <= max_n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(max_n - i + 1));
            vint32m1_t vone = __riscv_vmv_v_x_i32m1((int32_t)1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prime + i), vone, vl);
            i += (int)vl;
        }
    }

    for (int i = 2; i <= max_n; ++i) {
        if (prime[i]) {
            int j = i + i;
            if (j > max_n) {
                continue;
            }

            size_t count = (size_t)((max_n - j) / i + 1);
            int32_t *p = (int32_t *)(prime + j);
            ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
            while (count != 0) {
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1((int32_t)0, vl);
                __riscv_vsse32_v_i32m1(p, stride, vzero, vl);
                p += (ptrdiff_t)(vl * (size_t)i);
                count -= vl;
            }
        }
    }
}
