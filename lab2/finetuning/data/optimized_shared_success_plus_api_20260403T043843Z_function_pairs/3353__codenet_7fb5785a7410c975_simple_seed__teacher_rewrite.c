/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3353
 * Dataset record id: teacher::codenet_7fb5785a7410c975_simple_seed::grounded_direct_v1
 * sample_id: codenet_7fb5785a7410c975_simple_seed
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
void mark_composites(int *isPrime_table, int pmax, int sqrtmax) {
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
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *isPrime_table, int pmax, int sqrtmax)
{
    if (pmax > 0) isPrime_table[0] = 0;
    if (pmax > 1) isPrime_table[1] = 0;

    for (int i = 2; i <= sqrtmax; ++i) {
        if (!isPrime_table[i]) continue;

        const int64_t start64 = (int64_t)i * (int64_t)i;
        if (start64 >= (int64_t)pmax) continue;

        const int64_t jmax64 = ((int64_t)pmax - 1) / (int64_t)i;
        int64_t count64 = jmax64 - (int64_t)i + 1;
        if (count64 <= 0) continue;

        int *base = isPrime_table + (int)start64;
        const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);

        while (count64 > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)count64);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, stride_bytes, vzero, vl);

            base += (ptrdiff_t)i * (ptrdiff_t)vl;
            count64 -= (int64_t)vl;
        }
    }
}
