/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6176
 * Dataset record id: teacher::codenet_9ed70d8ec8cea41d_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9ed70d8ec8cea41d_simple_seed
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
void simple_seed_sieve(int *restrict is_prime, int max_) {
    for (int i = 0; i < max_; ++i) {
        is_prime[i] = 1;
    }
    if (max_ > 0) is_prime[0] = 0;
    if (max_ > 1) is_prime[1] = 0;

    for (int i = 2; i < max_; ++i) {
        if (is_prime[i]) {
            for (int j = i * 2; j < max_; j += i) {
                is_prime[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed_sieve(int *restrict is_prime, int max_) {
    if (max_ <= 0) return;

    int i = 0;
    int32_t *p = (int32_t *)is_prime;
    while (i < max_) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_ - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p + i, vone, vl);
        i += (int)vl;
    }

    is_prime[0] = 0;
    if (max_ > 1) is_prime[1] = 0;

    for (int prime = 2; prime < max_; ++prime) {
        if (is_prime[prime]) {
            int j = prime + prime;
            ptrdiff_t stride_bytes = (ptrdiff_t)prime * (ptrdiff_t)sizeof(int32_t);
            while (j < max_) {
                size_t count = (size_t)((max_ - j + prime - 1) / prime);
                size_t vl = __riscv_vsetvl_e32m1(count);
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(is_prime + j), stride_bytes, vz, vl);
                j += prime * (int)vl;
            }
        }
    }
}
