/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2543
 * Dataset record id: teacher::codenet_5bc5d4a749fbdc58_simple_seed::grounded_direct_v1
 * sample_id: codenet_5bc5d4a749fbdc58_simple_seed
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
void simple_seed(int *restrict arr, int max) {
    for (int i = 2; (long long)i * i < max; ++i) {
        if (arr[i]) {
            for (int j = i * 2; j < max; j += i) {
                arr[j] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void simple_seed(int *restrict arr, int max)
{
    for (int i = 2; (long long)i * (long long)i < (long long)max; ++i) {
        if (arr[i]) {
            int j = i * 2;
            ptrdiff_t stride_bytes = (ptrdiff_t)i * (ptrdiff_t)sizeof(int);
            while (j < max) {
                size_t remain = (size_t)(((long long)(max - j) + (long long)i - 1LL) / (long long)i);
                size_t vl = __riscv_vsetvl_e32m4(remain);
                vint32m4_t vzero = __riscv_vmv_v_x_i32m4(0, vl);
                __riscv_vsse32_v_i32m4((int32_t *)(arr + j), stride_bytes, vzero, vl);
                j = (int)((long long)j + (long long)vl * (long long)i);
            }
        }
    }
}
