/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2751
 * Dataset record id: teacher::codenet_65b2c586dfa5e0b7_simple_seed::grounded_direct_v1
 * sample_id: codenet_65b2c586dfa5e0b7_simple_seed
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
void makeprime(int c, int *restrict prime) {
    for (int i = 1; i <= c; ++i) {
        prime[i] = 1;
    }
    if (c >= 1) {
        prime[1] = 0;
    }
    for (int i = 2; i * i <= c; ++i) {
        int active = (prime[i] != 0);
        for (int j = 2; j * i <= c; ++j) {
            int idx = j * i;
            prime[idx] = active ? 0 : prime[idx];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void makeprime(int c, int *restrict prime)
{
    if (c <= 0) {
        return;
    }

    int i = 1;
    int32_t *p32 = (int32_t *)prime;
    while (i <= c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i + 1));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(p32 + i, vone, vl);
        i += (int)vl;
    }

    prime[1] = 0;

    for (int ii = 2; ii * ii <= c; ++ii) {
        if (prime[ii] == 0) {
            continue;
        }

        const ptrdiff_t bstride = (ptrdiff_t)ii * (ptrdiff_t)sizeof(int32_t);
        int idx = ii + ii;
        while (idx <= c) {
            size_t remaining = (size_t)((c - idx) / ii) + 1;
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(prime + idx), bstride, vzero, vl);
            idx += (int)vl * ii;
        }
    }
}
