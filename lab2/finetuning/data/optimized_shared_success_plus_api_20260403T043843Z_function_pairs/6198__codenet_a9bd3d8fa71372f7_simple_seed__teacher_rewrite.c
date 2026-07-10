/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6198
 * Dataset record id: teacher::codenet_a9bd3d8fa71372f7_simple_seed::whitelist_strict_v1
 * sample_id: codenet_a9bd3d8fa71372f7_simple_seed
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
void copy(const int *restrict a, int *restrict b) {
    for (int i = 0; i < 6; ++i) {
        b[i] = a[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy(const int *restrict a, int *restrict b)
{
    size_t vl = __riscv_vsetvl_e32m1(6);
    vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)a, vl);
    __riscv_vse32_v_i32m1((int32_t *)b, va, vl);

    if (vl < 6) {
        size_t vl2 = __riscv_vsetvl_e32m1(6 - vl);
        vint32m1_t va2 = __riscv_vle32_v_i32m1((const int32_t *)(a + vl), vl2);
        __riscv_vse32_v_i32m1((int32_t *)(b + vl), va2, vl2);
    }
}
