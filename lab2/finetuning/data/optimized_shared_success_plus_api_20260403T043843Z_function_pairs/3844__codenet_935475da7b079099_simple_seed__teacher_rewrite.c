/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3844
 * Dataset record id: teacher::codenet_935475da7b079099_simple_seed::grounded_direct_v1
 * sample_id: codenet_935475da7b079099_simple_seed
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
int max_value(const int *a, int n) {
    int i;
    int max = a[0];
    for (i = 1; i < n; i++) {
        if (max < a[i]) {
            max = a[i];
        }
    }
    return max;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int max_value(const int *a, int n)
{
    int max = a[0];
    if (n <= 1) return max;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmax_v = __riscv_vmv_v_x_i32m1((int32_t)max, vlmax);

    size_t i = 1;
    size_t n_sz = (size_t)n;
    for (; i + vlmax <= n_sz; i += vlmax) {
        vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a + i), vlmax);
        vmax_v = __riscv_vmax_vv_i32m1(vmax_v, va, vlmax);
    }

    size_t remaining = n_sz - i;
    if (remaining) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vbool32_t mask =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)remaining, vlmax);
        vint32m1_t va =
            __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(a + i), vlmax);
        vmax_v = __riscv_vmax_vv_i32m1_m(mask, vmax_v, va, vlmax);
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)max, 1);
    vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vmax_v, vinit, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(vred);
}
