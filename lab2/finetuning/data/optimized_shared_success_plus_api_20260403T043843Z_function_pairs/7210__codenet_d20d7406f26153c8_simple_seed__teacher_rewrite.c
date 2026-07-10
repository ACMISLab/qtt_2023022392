/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7210
 * Dataset record id: teacher::codenet_d20d7406f26153c8_simple_seed::skeleton_first_v1
 * sample_id: codenet_d20d7406f26153c8_simple_seed
 * split: val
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
void bubble_sort_int_asc(int *restrict a, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = n - 1; j >= i + 1; --j) {
            if (a[j] < a[j - 1]) {
                int t = a[j];
                a[j] = a[j - 1];
                a[j - 1] = t;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort_int_asc(int *restrict a, int n)
{
    if (n <= 1) {
        return;
    }
    for (int i = 1; i < n; ++i) {
        int key = a[i];

        int pos = i;
        while (pos > 0 && a[pos - 1] > key) {
            --pos;
        }

        if (pos != i) {
            int k = i - 1;
            while (k >= pos) {
                size_t rem = (size_t)(k - pos + 1);
                size_t vl = __riscv_vsetvl_e32m1(rem);
                int start = k - (int)vl + 1;

                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(a + start), vl);
                __riscv_vse32_v_i32m1((int32_t *)(a + start + 1), v, vl);

                k -= (int)vl;
            }
            a[pos] = key;
        }
    }
}
