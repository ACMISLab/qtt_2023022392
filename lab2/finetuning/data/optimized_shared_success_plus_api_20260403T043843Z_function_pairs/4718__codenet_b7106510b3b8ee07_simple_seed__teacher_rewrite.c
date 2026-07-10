/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4718
 * Dataset record id: teacher::codenet_b7106510b3b8ee07_simple_seed::grounded_direct_v1
 * sample_id: codenet_b7106510b3b8ee07_simple_seed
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
void rotate_split_copy(const int *array, int *sarray, int p, int c) {
    int j = 0;
    for (int i = p - 1; i < p - 1 + c; ++i) {
        sarray[j] = array[i];
        ++j;
    }
    j = c;
    for (int i = 0; i < p - 1; ++i) {
        sarray[j] = array[i];
        ++j;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rotate_split_copy(const int *array, int *sarray, int p, int c)
{
    const int offset = p - 1;

    const int32_t *src1 = (const int32_t *)array + offset;
    int32_t *dst1 = (int32_t *)sarray;
    for (int j = 0; j < c;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(c - j));
        vint32m1_t v = __riscv_vle32_v_i32m1(src1 + j, vl);
        __riscv_vse32_v_i32m1(dst1 + j, v, vl);
        j += (int)vl;
    }

    const int n2 = offset;
    const int32_t *src2 = (const int32_t *)array;
    int32_t *dst2 = (int32_t *)sarray + c;
    for (int i = 0; i < n2;) {
        unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)(n2 - i));
        vint32m1_t v = __riscv_vle32_v_i32m1(src2 + i, vl);
        __riscv_vse32_v_i32m1(dst2 + i, v, vl);
        i += (int)vl;
    }
}
