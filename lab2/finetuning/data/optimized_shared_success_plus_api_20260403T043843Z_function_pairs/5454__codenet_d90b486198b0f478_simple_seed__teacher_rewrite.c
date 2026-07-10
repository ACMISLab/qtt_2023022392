/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5454
 * Dataset record id: teacher::codenet_d90b486198b0f478_simple_seed::grounded_direct_v1
 * sample_id: codenet_d90b486198b0f478_simple_seed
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
int simple_seed_sieve(_Bool *restrict isPrime_table, int pmax, int sqrtmax) {
    int i, j;
    if (pmax > 0) isPrime_table[0] = 0;
    if (pmax > 1) isPrime_table[1] = 0;
    for (i = 2; i <= sqrtmax; ++i) {
        if (isPrime_table[i]) {
            for (j = i; i * j < pmax; ++j) {
                isPrime_table[i * j] = 0;
            }
        }
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_sieve(_Bool *restrict isPrime_table, int pmax, int sqrtmax)
{
    int i;
    if (pmax > 0) isPrime_table[0] = 0;
    if (pmax > 1) isPrime_table[1] = 0;

    uint8_t *base = (uint8_t *)isPrime_table;

    for (i = 2; i <= sqrtmax; ++i) {
        if (isPrime_table[i]) {
            int64_t start = (int64_t)i * (int64_t)i;
            if (start >= (int64_t)pmax) continue;

            int64_t remaining = (((int64_t)pmax - 1) - start) / (int64_t)i + 1;
            uint8_t *p = base + start;

            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e8m1((size_t)remaining);
                vuint8m1_t vz = __riscv_vmv_v_x_u8m1((uint8_t)0, vl);
                __riscv_vsse8_v_u8m1(p, (ptrdiff_t)i, vz, vl);
                p += (ptrdiff_t)vl * (ptrdiff_t)i;
                remaining -= (int64_t)vl;
            }
        }
    }
    return 0;
}
