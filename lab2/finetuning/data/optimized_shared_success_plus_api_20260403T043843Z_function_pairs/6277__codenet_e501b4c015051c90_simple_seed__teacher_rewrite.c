/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6277
 * Dataset record id: teacher::codenet_e501b4c015051c90_simple_seed::whitelist_strict_v1
 * sample_id: codenet_e501b4c015051c90_simple_seed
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
void mark_non_primes(int pMAX, int *restrict is_prim, int (*isPrim)(int)) {
    if (pMAX > 0) is_prim[0] = 0;
    if (pMAX > 1) is_prim[1] = 0;

    for (int i = 2; i < pMAX; ++i) {
        if (isPrim(i)) {
            for (int j = i + i; j < pMAX; j += i) {
                is_prim[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void mark_non_primes(int pMAX, int *restrict is_prim, int (*isPrim)(int))
{
    if (pMAX > 0) is_prim[0] = 0;
    if (pMAX > 1) is_prim[1] = 0;

    for (int i = 2; i < pMAX; ++i) {
        if (isPrim(i)) {
            int step = i;
            int j = i + i;
            ptrdiff_t stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);

            while (j < pMAX) {
                size_t count = ((size_t)(pMAX - 1 - j) / (size_t)step) + 1u;
                size_t vl = __riscv_vsetvl_e32m1(count);

                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vsse32_v_i32m1((int32_t *)(is_prim + j), stride, vz, vl);

                j += (int)(vl * (size_t)step);
            }
        }
    }
}
