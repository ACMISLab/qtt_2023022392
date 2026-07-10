/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2641
 * Dataset record id: teacher::codenet_6084e2d55ae809cf_simple_seed::grounded_direct_v1
 * sample_id: codenet_6084e2d55ae809cf_simple_seed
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
void bubble_zero_up_column_at(int *restrict a, int cols, int i, int k)
{
    if (a[i * cols + k] == 0) {
        for (int j = i; j > 0; --j) {
            int curr = j * cols + k;
            int prev = (j - 1) * cols + k;
            int tmp = a[curr];
            a[curr] = a[prev];
            a[prev] = tmp;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void bubble_zero_up_column_at(int *restrict a, int cols, int i, int k)
{
    if (a[i * cols + k] != 0) {
        return;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int32_t);
    int32_t *base = (int32_t *)a + k;

    int t = i;
    while (t > 0) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)t);
        int start = t - (int)vl;

        const int32_t *src = base + (ptrdiff_t)start * (ptrdiff_t)cols;
        int32_t *dst = base + (ptrdiff_t)(start + 1) * (ptrdiff_t)cols;

        vint32m1_t v = __riscv_vlse32_v_i32m1(src, byte_stride, vl);
        __riscv_vsse32_v_i32m1(dst, byte_stride, v, vl);

        t = start;
    }

    base[0] = 0;
}
