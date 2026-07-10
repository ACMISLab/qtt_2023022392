/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4955
 * Dataset record id: teacher::codenet_c1eb81f18ac6d7c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_c1eb81f18ac6d7c5_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int minimize_linear_cost(const int *values, int n, int base) {
    int ans = base;
    for (int i = 0; i < n; ++i) {
        int cand = i + (base - values[i]);
        if (cand < ans) ans = cand;
    }
    return ans;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int minimize_linear_cost(const int *values, int n, int base)
{
    if (n <= 0) {
        return base;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vmin = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vval = __riscv_vle32_v_i32m1((const int32_t *)(values + i), vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);
        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vidx, vval, vl);
        vmin = __riscv_vmin_vv_i32m1(vmin, vdiff, vl);

        i += (int)vl;
    }

    vint32m1_t vinit0 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredmin_vs_i32m1_i32m1(vmin, vinit0, vlmax);
    int min_diff = __riscv_vmv_x_s_i32m1_i32(vred);

    if (min_diff < 0) {
        return base + min_diff;
    }
    return base;
}
