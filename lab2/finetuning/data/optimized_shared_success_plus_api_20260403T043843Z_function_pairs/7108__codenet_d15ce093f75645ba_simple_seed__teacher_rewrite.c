/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7108
 * Dataset record id: teacher::codenet_d15ce093f75645ba_simple_seed::grounded_direct_v1
 * sample_id: codenet_d15ce093f75645ba_simple_seed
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
int calcdif(const int *restrict a, int n) {
    int min = a[1] - a[0];
    for (int i = 1; i < n - 1; ++i) {
        int diff = a[i + 1] - a[i];
        min = (diff < min) ? diff : min;
    }
    return min;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int calcdif(const int *restrict a, int n)
{
    int min = a[1] - a[0];
    int m = n - 1;
    int i = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)m);
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1((int32_t)min, vlmax);

    while (i < m) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(m - i));
        vint32m1_t vcur = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vl);
        vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(a + i + 1), vl);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vnext, vcur, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vdiff, vl);

        i += (int)vl;
    }

    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vmin, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
