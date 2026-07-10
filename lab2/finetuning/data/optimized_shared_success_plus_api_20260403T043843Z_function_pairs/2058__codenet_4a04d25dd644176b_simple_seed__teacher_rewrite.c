/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2058
 * Dataset record id: teacher::codenet_4a04d25dd644176b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4a04d25dd644176b_simple_seed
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
void build_prime_table(int *prime, int max_n)
{
    int i, j;
    prime[0] = 0;
    prime[1] = 0;
    for (i = 2; i <= max_n; ++i) {
        prime[i] = 1;
    }
    for (i = 2; i <= max_n; ++i) {
        if (prime[i]) {
            for (j = i * 2; j <= max_n; j += i) {
                prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_table(int *prime, int max_n)
{
    int i, j;
    prime[0] = 0;
    prime[1] = 0;

    for (i = 2; i <= max_n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_n - i + 1));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime + i), vone, vl);
        i += (int)vl;
    }

    for (i = 2; i <= max_n; ++i) {
        if (prime[i]) {
            j = i + i;
            for (; j <= max_n; ) {
                size_t remaining = (size_t)((max_n - j) / i + 1);
                size_t vl = __riscv_vsetvl_e32m1(remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int32_t);
                __riscv_vsse32_v_i32m1((int32_t *)(prime + j), stride_bytes, vzero, vl);
                j += (int)(vl * (size_t)i);
            }
        }
    }
}
