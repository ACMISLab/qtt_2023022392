/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1811
 * Dataset record id: teacher::codenet_411499f6eba6ee0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_411499f6eba6ee0d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void split_result(const int *result, int *first1, int size1, int *first2, int size2) {
    int k;
    int total = size1 + size2;
    for (k = 0; k < total; ++k) {
        if (k < size1) {
            first1[k] = result[k];
        } else {
            first2[k - size1] = result[k];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_result(const int *result, int *first1, int size1, int *first2, int size2)
{
    int i = 0;
    for (; i < size1; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(size1 - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(result + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(first1 + i), v, vl);
        i += (int)vl;
    }

    i = 0;
    for (; i < size2; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(size2 - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(result + size1 + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(first2 + i), v, vl);
        i += (int)vl;
    }
}
