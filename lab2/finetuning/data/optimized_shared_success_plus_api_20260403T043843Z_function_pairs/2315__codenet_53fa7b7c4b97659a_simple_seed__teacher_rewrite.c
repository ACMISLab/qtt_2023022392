/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2315
 * Dataset record id: teacher::codenet_53fa7b7c4b97659a_simple_seed::grounded_direct_v1
 * sample_id: codenet_53fa7b7c4b97659a_simple_seed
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
void split_and_merge_halves(const int *restrict a, int n, int **restrict a1, int **restrict a2, int *(*merge_fn)(int *, int)) {
    int half = n / 2;
    for (int i = 0; i < half; ++i) {
        (*a1)[i] = a[i];
    }
    for (int i = half; i < n; ++i) {
        (*a2)[i - half] = a[i];
    }
    *a1 = merge_fn(*a1, half);
    *a2 = merge_fn(*a2, n - half);
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void split_and_merge_halves(const int *restrict a, int n, int **restrict a1, int **restrict a2, int *(*merge_fn)(int *, int))
{
    int half = n / 2;
    int *dst1 = *a1;
    int *dst2 = *a2;

    int i = 0;
    for (; i < half; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(half - i));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(a + i), vl);
        __riscv_vse32_v_i32m8((int32_t *)(dst1 + i), v, vl);
        i += (int)vl;
    }

    int m = n - half;
    int j = 0;
    for (; j < m; ) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(m - j));
        vint32m8_t v = __riscv_vle32_v_i32m8((const int32_t *)(a + half + j), vl);
        __riscv_vse32_v_i32m8((int32_t *)(dst2 + j), v, vl);
        j += (int)vl;
    }

    *a1 = merge_fn(dst1, half);
    *a2 = merge_fn(dst2, m);
}
