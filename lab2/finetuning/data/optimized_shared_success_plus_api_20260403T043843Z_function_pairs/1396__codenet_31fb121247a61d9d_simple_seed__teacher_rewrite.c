/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1396
 * Dataset record id: teacher::codenet_31fb121247a61d9d_simple_seed::grounded_direct_v1
 * sample_id: codenet_31fb121247a61d9d_simple_seed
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
void copy_through_buffer(int *array, int *sarray, int N) {
    int j = 0;
    for (int i = 0; i < N; ++i) {
        sarray[j] = array[i];
        ++j;
    }
    for (int i = 0; i < N; ++i) {
        array[i] = sarray[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void copy_through_buffer(int *array, int *sarray, int N)
{
    if (N <= 0) return;

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(N - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(array + i), vl);
        __riscv_vse32_v_i32m4((int32_t *)(sarray + i), v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m4((size_t)(N - i));
        vint32m4_t v = __riscv_vle32_v_i32m4((const int32_t *)(sarray + i), vl);
        __riscv_vse32_v_i32m4((int32_t *)(array + i), v, vl);
        i += (int)vl;
    }
}
