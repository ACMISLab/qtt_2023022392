/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3930
 * Dataset record id: teacher::codenet_9644a114450680ec_simple_seed::grounded_direct_v1
 * sample_id: codenet_9644a114450680ec_simple_seed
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
int min_adjacent_diff(const int *restrict a, int n) {
    if (n < 2) {
        return 0;
    }
    int mini = a[0] - a[1];
    for (int i = 1; i < n - 1; ++i) {
        int d = a[i] - a[i + 1];
        mini = (d < mini) ? d : mini;
    }
    return mini;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int min_adjacent_diff(const int *restrict a, int n)
{
    if (n < 2) {
        return 0;
    }

    const int pairs = n - 1;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);

    vint32m1_t vminv = __riscv_vmv_v_x_i32m1((int32_t)INT32_MAX, vlmax);

    int i = 0;
    while (i < pairs) {
        size_t remaining = (size_t)(pairs - i);
        size_t chunk = remaining < vlmax ? remaining : vlmax;

        vbool32_t mask =
            __riscv_vmsltu_vx_u32m1_b32(vidx, (uint32_t)chunk, vlmax);

        const vint32m1_t va = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(a + i), vlmax);
        const vint32m1_t vb = __riscv_vle32_v_i32m1_m(mask, (const int32_t *)(a + i + 1), vlmax);
        const vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vlmax);
        vminv = __riscv_vmin_vv_i32m1_m(mask, vminv, vdiff, vlmax);

        i += (int)chunk;
    }

    const vint32m1_t vinit = __riscv_vmv_v_x_i32m1((int32_t)INT32_MAX, vlmax);
    const vint32m1_t vres = __riscv_vredmin_vs_i32m1_i32m1(vminv, vinit, vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vres);
}
