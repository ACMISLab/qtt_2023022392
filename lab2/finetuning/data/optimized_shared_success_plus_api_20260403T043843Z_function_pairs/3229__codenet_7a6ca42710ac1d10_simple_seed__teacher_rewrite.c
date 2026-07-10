/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3229
 * Dataset record id: teacher::codenet_7a6ca42710ac1d10_simple_seed::grounded_direct_v1
 * sample_id: codenet_7a6ca42710ac1d10_simple_seed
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
void insertion_sort_desc(int *restrict a, int L) {
    for (int i = 1; i < L; ++i) {
        int j = i - 1;
        int v = a[i];
        while (j >= 0 && a[j] < v) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = v;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insertion_sort_desc(int *restrict a, int L)
{
    if (L <= 1) return;

    for (int i = 1; i < L; ++i) {
        int v = a[i];

        int pos = i;
        while (pos > 0 && a[pos - 1] < v) {
            --pos;
        }
        if (pos == i) {
            continue;
        }

        int k = i - 1;
        while (k >= pos) {
            size_t remaining = (size_t)(k - pos + 1);
            size_t vl = __riscv_vsetvl_e32m1(remaining);

            int start = k - (int)vl + 1;
            vint32m1_t block = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
            __riscv_vse32_v_i32m1((int32_t *)(a + start + 1), block, vl);

            k -= (int)vl;
        }

        a[pos] = v;
    }
}
