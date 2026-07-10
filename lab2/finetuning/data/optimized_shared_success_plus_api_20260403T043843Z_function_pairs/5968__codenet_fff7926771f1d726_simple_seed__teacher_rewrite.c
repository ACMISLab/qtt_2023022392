/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5968
 * Dataset record id: teacher::codenet_fff7926771f1d726_simple_seed::grounded_direct_v1
 * sample_id: codenet_fff7926771f1d726_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: mat2d_fp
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
float update_diff_and_mark(int l, int r, int i, const float *p2, int *to_erase, int cols) {
    float diff = (float)(r - l) * p2[i];
    for (int j = l; j < r; ++j) {
        to_erase[j * cols + i] = 1;
    }
    return diff;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
float update_diff_and_mark(int l, int r, int i, const float *p2, int *to_erase, int cols)
{
    float diff = (float)(r - l) * p2[i];

    int j = l;
    const ptrdiff_t stride_bytes = (ptrdiff_t)cols * (ptrdiff_t)sizeof(int);
    int *base = to_erase + (ptrdiff_t)l * (ptrdiff_t)cols + (ptrdiff_t)i;

    while (j < r) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(r - j));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vsse32_v_i32m1(base, stride_bytes, vone, vl);
        j += (int)vl;
        base += (ptrdiff_t)vl * (ptrdiff_t)cols;
    }

    return diff;
}
