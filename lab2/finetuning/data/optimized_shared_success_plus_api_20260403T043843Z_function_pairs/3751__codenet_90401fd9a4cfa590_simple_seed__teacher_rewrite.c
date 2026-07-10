/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3751
 * Dataset record id: teacher::codenet_90401fd9a4cfa590_simple_seed::grounded_direct_v1
 * sample_id: codenet_90401fd9a4cfa590_simple_seed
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
void build_is_prime_table(int M, int *isPrime) {
    int limit = M * 2;
    isPrime[0] = 0;
    isPrime[1] = 0;
    for (int i = 2; i <= limit; ++i) {
        isPrime[i] = 1;
    }
    for (int i = 2; i * i <= limit; ++i) {
        if (isPrime[i]) {
            for (int j = i + i; j <= limit; j += i) {
                isPrime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_is_prime_table(int M, int *isPrime)
{
    int limit = M * 2;
    isPrime[0] = 0;
    isPrime[1] = 0;

    if (limit >= 2) {
        int i = 2;
        while (i <= limit) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i + 1));
            vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
            __riscv_vse32_v_i32m1((int32_t *)(isPrime + i), vones, vl);
            i += (int)vl;
        }
    }

    for (int i = 2; i * i <= limit; ++i) {
        if (isPrime[i]) {
            int j = i + i;
            if (j <= limit) {
                size_t rem = (size_t)((limit - j) / i + 1);
                ptrdiff_t stride = (ptrdiff_t)i * (ptrdiff_t)sizeof(isPrime[0]);
                int *p = isPrime + j;
                while (rem > 0) {
                    size_t vl = __riscv_vsetvl_e32m1(rem);
                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)p, stride, vzero, vl);
                    p += (ptrdiff_t)vl * (ptrdiff_t)i;
                    rem -= vl;
                }
            }
        }
    }
}
