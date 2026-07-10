/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6084
 * Dataset record id: teacher::codenet_5d5a006e421a59cf_simple_seed::whitelist_strict_v1
 * sample_id: codenet_5d5a006e421a59cf_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
void insertion_sort(int n, float *restrict a) {
    for (int i = 1; i < n; ++i) {
        float tmp = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > tmp) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = tmp;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void insertion_sort(int n, float *restrict a)
{
    if (n <= 1) {
        return;
    }
    for (int i = 1; i < n; ++i) {
        float tmp = a[i];

        int j = i - 1;
        while (j >= 0 && a[j] > tmp) {
            --j;
        }
        int pos = j + 1;

        if (pos < i) {
            int k = i - 1;
            while (k >= pos) {
                size_t avl = (size_t)(k - pos + 1);
                size_t vl = __riscv_vsetvl_e32m1(avl);
                int start = k - (int)vl + 1;

                vfloat32m1_t v = __riscv_vle32_v_f32m1(a + start, vl);
                __riscv_vse32_v_f32m1(a + start + 1, v, vl);

                k -= (int)vl;
            }
        }

        a[pos] = tmp;
    }
}
