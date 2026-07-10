/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6248
 * Dataset record id: teacher::codenet_c858f850c205f925_simple_seed::whitelist_strict_v1
 * sample_id: codenet_c858f850c205f925_simple_seed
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
void mark_composites(int *table, int Number) {
    if (Number > 1) {
        table[1] = 0;
    }
    for (int i = 2; i < Number; ++i) {
        if (table[i]) {
            for (int j = i + i; j < Number; j += i) {
                table[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_composites(int *table, int Number)
{
    if (Number > 1) {
        table[1] = 0;
    }

    for (int i = 2; i < Number; ++i) {
        if (table[i]) {
            int j = i + i;
            const ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j < Number) {
                int remaining = (Number - 1 - j) / i + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(table + j), stride_bytes, vzero, vl);
                j += (int)((size_t)i * vl);
            }
        }
    }
}
