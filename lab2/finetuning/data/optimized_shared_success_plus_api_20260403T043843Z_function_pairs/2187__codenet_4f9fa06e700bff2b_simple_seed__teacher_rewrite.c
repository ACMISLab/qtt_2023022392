/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2187
 * Dataset record id: teacher::codenet_4f9fa06e700bff2b_simple_seed::grounded_direct_v1
 * sample_id: codenet_4f9fa06e700bff2b_simple_seed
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
void simple_seed(int *restrict arr, int MAX) {
    for (int i = 0; i < MAX; ++i) {
        arr[i] = 1;
    }
    arr[1] = 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict arr, int MAX)
{
    for (int i = 0; i < MAX; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(MAX - i));
        vint32m8_t v = __riscv_vmv_v_x_i32m8(1, vl);
        __riscv_vse32_v_i32m8((int32_t *)(arr + i), v, vl);
        i += (int)vl;
    }
    arr[1] = 0;
}
