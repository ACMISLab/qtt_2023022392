/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1799
 * Dataset record id: teacher::codenet_408110ce1327ca0c_simple_seed::grounded_direct_v1
 * sample_id: codenet_408110ce1327ca0c_simple_seed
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
void selection_sort_copy_int(const int *restrict a, int *restrict b, int n) {
    for (int i = 0; i < n; ++i) {
        b[i] = a[i];
    }
    for (int i = 0; i < n - 1; ++i) {
        int min_i = i;
        for (int j = i + 1; j < n; ++j) {
            min_i = (b[min_i] > b[j]) ? j : min_i;
        }
        int tmp = b[i];
        int do_swap = (min_i != i);
        b[i] = do_swap ? b[min_i] : b[i];
        b[min_i] = do_swap ? tmp : b[min_i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void selection_sort_copy_int(const int *restrict a, int *restrict b, int n)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(b + i), va, vl);
        i += (int)vl;
    }

    for (int si = 0; si < n - 1; ++si) {
        int min_i = si;
        for (int j = si + 1; j < n; ++j) {
            min_i = (b[min_i] > b[j]) ? j : min_i;
        }
        int tmp = b[si];
        int do_swap = (min_i != si);
        b[si] = do_swap ? b[min_i] : b[si];
        b[min_i] = do_swap ? tmp : b[min_i];
    }
}
