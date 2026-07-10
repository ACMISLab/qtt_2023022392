/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4626
 * Dataset record id: teacher::codenet_b2f8d229e34840b9_simple_seed::grounded_direct_v1
 * sample_id: codenet_b2f8d229e34840b9_simple_seed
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
void rotate_right_simple(int *array, int *sarray, int N, int c) {
    int p = N - c + 1;
    int j = 0;

    for (int i = p - 1; i < N; i++) {
        sarray[j] = array[i];
        j++;
    }

    j = c;
    for (int i = 0; i < p - 1; i++) {
        sarray[j] = array[i];
        j++;
    }

    for (int i = 0; i < N; i++) {
        array[i] = sarray[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_right_simple(int *array, int *sarray, int N, int c)
{
    int p = N - c + 1;
    const int32_t *src32 = (const int32_t *)(const void *)array;
    int32_t *tmp32 = (int32_t *)(void *)sarray;

    int j = 0;
    for (int i = p - 1; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(N - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(src32 + i, vl);
        __riscv_vse32_v_i32m8(tmp32 + j, v, vl);
        i += (int)vl;
        j += (int)vl;
    }

    j = c;
    for (int i = 0, end = p - 1; i < end; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(end - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(src32 + i, vl);
        __riscv_vse32_v_i32m8(tmp32 + j, v, vl);
        i += (int)vl;
        j += (int)vl;
    }

    int32_t *dst32 = (int32_t *)(void *)array;
    for (int i = 0; i < N; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(N - i));
        vint32m8_t v = __riscv_vle32_v_i32m8(tmp32 + i, vl);
        __riscv_vse32_v_i32m8(dst32 + i, v, vl);
        i += (int)vl;
    }
}
