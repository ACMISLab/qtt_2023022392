/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6210
 * Dataset record id: teacher::codenet_ab4803198e7def5b_simple_seed::whitelist_strict_v1
 * sample_id: codenet_ab4803198e7def5b_simple_seed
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
void sieve_mark_simple(unsigned char *isPrime_table, int pmax, int sqrtmax) {
    int i, j;
    if (pmax > 0) isPrime_table[0] = 0;
    if (pmax > 1) isPrime_table[1] = 0;
    for (i = 2; i <= sqrtmax && i < pmax; ++i) {
        if (isPrime_table[i]) {
            for (j = i; i * j < pmax; ++j) {
                isPrime_table[i * j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void sieve_mark_simple(unsigned char *isPrime_table, int pmax, int sqrtmax)
{
    int i;

    if (pmax > 0) isPrime_table[0] = 0;
    if (pmax > 1) isPrime_table[1] = 0;

    for (i = 2; i <= sqrtmax && i < pmax; ++i) {
        if (isPrime_table[i]) {
            int k = i * i;
            if (k < 0) continue;
            while (k < pmax) {
                int remaining = (pmax - k + i - 1) / i;
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t v0 = __riscv_vmv_v_x_u8m1(0, vl);
                __riscv_vsse8_v_u8m1((uint8_t *)isPrime_table + (size_t)k, (ptrdiff_t)i, v0, vl);
                k += i * (int)vl;
            }
        }
    }
}
