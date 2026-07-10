/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3118
 * Dataset record id: teacher::codenet_759766006daab8ff_simple_seed::grounded_direct_v1
 * sample_id: codenet_759766006daab8ff_simple_seed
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
void bubble_sort_simple(int *restrict p, int n) {
    int i, j, temp;
    for (i = 0; i < n - 1; ++i) {
        for (j = n - 1; j > i; --j) {
            if (p[j - 1] > p[j]) {
                temp = p[j];
                p[j] = p[j - 1];
                p[j - 1] = temp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_sort_simple(int *restrict p, int n)
{
    if (n <= 1) return;

    const ptrdiff_t stride_bytes = (ptrdiff_t)(2 * (int)sizeof(int32_t));

    for (int pass = 0; pass < n; ++pass) {
        const int start = pass & 1;
        const int pair_count = (n - start) >> 1;

        int pair = 0;
        while (pair < pair_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pair_count - pair));

            int32_t *base_left = (int32_t *)(p + start + (pair << 1));
            int32_t *base_right = base_left + 1;

            vint32m1_t vleft = __riscv_vlse32_v_i32m1(base_left, stride_bytes, vl);
            vint32m1_t vright = __riscv_vlse32_v_i32m1(base_right, stride_bytes, vl);

            vint32m1_t vlo = __riscv_vmin_vv_i32m1(vleft, vright, vl);
            vint32m1_t vhi = __riscv_vmax_vv_i32m1(vleft, vright, vl);

            __riscv_vsse32_v_i32m1(base_left, stride_bytes, vlo, vl);
            __riscv_vsse32_v_i32m1(base_right, stride_bytes, vhi, vl);

            pair += (int)vl;
        }
    }
}
