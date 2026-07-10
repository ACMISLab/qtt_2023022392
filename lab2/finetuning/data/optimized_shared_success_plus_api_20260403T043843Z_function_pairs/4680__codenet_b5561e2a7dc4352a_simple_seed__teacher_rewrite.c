/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4680
 * Dataset record id: teacher::codenet_b5561e2a7dc4352a_simple_seed::grounded_direct_v1
 * sample_id: codenet_b5561e2a7dc4352a_simple_seed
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
int rotate_segment_left(int *arr, int k, int j, int last) {
    int itr2 = k;
    int first = arr[k];
    while (j < last) {
        arr[itr2] = arr[itr2 + 1];
        ++j;
        ++itr2;
    }
    arr[itr2] = first;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rotate_segment_left(int *arr, int k, int j, int last)
{
    int itr2 = k;
    int first = arr[k];

    if (j < last) {
        int len = last - j;
        int *dst = arr + k;
        const int *src = arr + k + 1;
        int i = 0;
        while (i < len) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);
            i += (int)vl;
        }
        itr2 = k + len;
    }

    arr[itr2] = first;
    return 1;
}
